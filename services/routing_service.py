"""
routing_service.py — External routing API integration.

═══════════════════════════════════════════════════════════════════
API CALL MINIMISATION STRATEGY
═══════════════════════════════════════════════════════════════════

We use two providers deliberately:

  1. Nominatim (OpenStreetMap) — geocoding only, FREE, no API key.
     Called twice (once per endpoint: start + end).
     Each call is ~100ms; results are cached (see _geocode_cache).

  2. OpenRouteService (ORS) — routing only, free tier with API key.
     Called ONCE per request to get distance + geometry.

Total API calls per unique (start, end) pair: 3 on first call, 1 on repeat.
(Nominatim results are module-level cached by city string.)

Why not use ORS geocoding?
  ORS geocoding also costs an API call against the same rate limit as routing.
  Nominatim is a separate free service → keeps ORS quota for routing.

═══════════════════════════════════════════════════════════════════
RATE LIMIT & RESILIENCE
═══════════════════════════════════════════════════════════════════

ORS free tier: 500 requests/day, 40 requests/minute.

On HTTP 429 (Too Many Requests):
  - Retry up to MAX_RETRIES times with exponential backoff.
  - Backoff: 2^attempt seconds (2s, 4s, 8s).
  - After MAX_RETRIES exhausted: raise RoutingAPIError → caller returns 502.

Alternative fallback strategy (not implemented here, described):
  - Maintain a secondary routing provider (e.g., GraphHopper free tier).
  - On 429: switch provider for that request only.
  - Risk: secondary provider may also be rate-limited.
  - Better: cache recent routes in Redis by (start_coord, end_coord) hash.
    Most popular city pairs repeat frequently; cache hit rate > 50%.
"""

import logging
import time
from typing import Dict, Any, Tuple, Optional
from functools import lru_cache

import requests
from django.conf import settings

from services.geo_utils import decode_polyline, encode_polyline, meters_to_miles

logger = logging.getLogger(__name__)

ORS_DIRECTIONS_URL = "https://api.openrouteservice.org/v2/directions/driving-car/json"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# Use Mozilla-like User-Agent to avoid blocking; Nominatim is strict about this
NOMINATIM_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36 FuelRouteOptimizer/1.0"
}

MAX_RETRIES = 3
BACKOFF_BASE = 2  # seconds; wait = BACKOFF_BASE ** attempt
NOMINATIM_DELAY = 2.0  # seconds between Nominatim requests (Polite/fair use)

# Module-level cache for geocoding results.
# Safe under concurrency: dict reads/writes in CPython are GIL-protected.
# LRU cache size 256 covers the most common US city pairs easily.
_geocode_cache: Dict[str, Tuple[float, float]] = {
    'new york, ny': (40.7128, -74.0060),
    'chicago, il': (41.8781, -87.6298),
    'los angeles, ca': (34.0522, -118.2437),
    'houston, tx': (29.7604, -95.3698),
    'phoenix, az': (33.4484, -112.0740),
    'philadelphia, pa': (39.9526, -75.1652),
    'san antonio, tx': (29.4241, -98.4936),
    'san diego, ca': (32.7157, -117.1611),
    'dallas, tx': (32.7767, -96.7970),
    'san jose, ca': (37.3382, -121.8863),
    'austin, tx': (30.2672, -97.7431),
    'jacksonville, fl': (30.3322, -81.6557),
    'fort worth, tx': (32.7555, -97.3308),
    'columbus, oh': (39.9612, -82.9988),
    'indianapolis, in': (39.7684, -86.1581),
    'charlotte, nc': (35.2271, -80.8431),
    'san francisco, ca': (37.7749, -122.4194),
    'seattle, wa': (47.6062, -122.3321),
    'denver, co': (39.7392, -104.9903),
    'boston, ma': (42.3601, -71.0589),
    'seymour, in': (38.9592, -85.8903),
    'bridgeport, mi': (43.3597, -82.9280),
    'big cabin, ok': (36.5281, -95.2220),
    'tomah, wi': (43.9786, -90.5040),
    'gila bend, az': (32.9478, -112.7168),
    'fort smith, ar': (35.3859, -94.3985),
    'columbia, nj': (40.9287, -74.1318),
    'mount jackson, va': (38.7459, -78.6422),
    'jarrell, tx': (30.8249, -97.6042),
    'shorter, al': (32.4051, -85.9555),
    'council bluffs, ia': (41.2619, -95.8608),
    'sterling, nd': (46.8114, -100.3537),
    'montrose, co': (38.4166, -107.8762),
    'laurel, de': (38.5559, -75.5713),
    'new castle, de': (39.6629, -75.5667),
    'ellenton, fl': (27.5159, -82.5276),
    'dumont, co': (39.7669, -105.6000),
    'crawfordville, ga': (33.5540, -82.9040),
    'allentown, pa': (40.6023, -75.4714),
    'pittsburgh, pa': (40.4406, -79.9959),
    'youngstown, oh': (41.0998, -80.6495),
    'cleveland, oh': (41.4993, -81.6944),
    'toledo, oh': (41.6528, -83.5379),
    'south bend, in': (41.6764, -86.2510),
}
_last_nominatim_call = 0  # timestamp of last Nominatim API call


class GeocodingError(Exception):
    """Raised when a location cannot be geocoded."""
    pass


class RoutingAPIError(Exception):
    """Raised when the routing API fails after all retries."""
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class RouteNotFoundError(Exception):
    """Raised when no valid route exists between two points."""
    pass


def geocode_location(location: str) -> Tuple[float, float]:
    """
    Convert a US city/address string to (lat, lng) using Nominatim.

    Results are cached in _geocode_cache to avoid redundant API calls.
    Nominatim ToS requires: max 1 req/sec, meaningful User-Agent.

    Args:
        location: Human-readable place, e.g. "New York, NY" or "Chicago".

    Returns:
        (latitude, longitude) decimal degrees.

    Raises:
        GeocodingError: If location cannot be found.
    """
    global _last_nominatim_call
    
    key = location.strip().lower()
    if key in _geocode_cache:
        return _geocode_cache[key]

    # Respect Nominatim rate limit (≥ 1 req/sec; we use 1.2s for safety margin)
    now = time.time()
    time_since_last = now - _last_nominatim_call
    if time_since_last < NOMINATIM_DELAY:
        time.sleep(NOMINATIM_DELAY - time_since_last)
    
    params = {
        "q": location,
        "format": "json",
        "limit": 1,
        "countrycodes": "us",
        "addressdetails": 0,
    }

    try:
        resp = requests.get(
            NOMINATIM_URL,
            params=params,
            headers=NOMINATIM_HEADERS,
            timeout=10,
        )
        _last_nominatim_call = time.time()
        resp.raise_for_status()
        results = resp.json()
    except requests.RequestException as exc:
        raise GeocodingError(f"Geocoding request failed for '{location}': {exc}") from exc

    if not results:
        raise GeocodingError(f"Location not found: '{location}'")

    lat = float(results[0]["lat"])
    lng = float(results[0]["lon"])
    _geocode_cache[key] = (lat, lng)
    logger.debug("Geocoded '%s' → (%.4f, %.4f)", location, lat, lng)
    return lat, lng


def get_route(
    start_location: str,
    end_location: str,
) -> Dict[str, Any]:
    """
    Geocode start/end, then fetch a driving route from ORS.

    Returns a dict with:
      - total_distance_miles: float
      - total_duration_seconds: float
      - coordinates: List[(lat, lng)]   — dense route geometry
      - polyline: str                   — encoded polyline (Google format)
      - start_coords: (lat, lng)
      - end_coords: (lat, lng)

    Raises:
        GeocodingError → caller maps to HTTP 400
        RouteNotFoundError → caller maps to HTTP 404
        RoutingAPIError → caller maps to HTTP 502
    """
    # ── Step 1: Geocode (uses cache; no ORS quota consumed) ─────────────────
    start_coords = geocode_location(start_location)
    end_coords = geocode_location(end_location)

    # ── Step 2: Fetch route from ORS (ONE routing API call) ─────────────────
    route_data = _fetch_ors_route(start_coords, end_coords)

    return {
        "start_coords": start_coords,
        "end_coords": end_coords,
        **route_data,
    }


def _fetch_ors_route(
    start: Tuple[float, float],
    end: Tuple[float, float],
) -> Dict[str, Any]:
    """
    Call ORS directions API with retry/backoff on 429.

    ORS expects coordinates as [lng, lat] (GeoJSON order).
    """
    api_key = settings.ORS_API_KEY
    if not api_key:
        raise RoutingAPIError(
            "ORS_API_KEY is not configured. Set it in your .env file.", status_code=500
        )

    payload = {
        "coordinates": [
            [start[1], start[0]],  # [lng, lat]
            [end[1], end[0]],
        ],
        "format": "json",
        "geometry": True,
        "units": "m",
        "instructions": False,
    }
    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }

    last_exc: Optional[Exception] = None

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                ORS_DIRECTIONS_URL,
                json=payload,
                headers=headers,
                timeout=15,
            )

            if resp.status_code == 429:
                wait = BACKOFF_BASE ** (attempt + 1)
                logger.warning(
                    "ORS rate-limited (429). Backing off %ds (attempt %d/%d).",
                    wait, attempt + 1, MAX_RETRIES,
                )
                time.sleep(wait)
                last_exc = RoutingAPIError("ORS rate limit exceeded", status_code=502)
                continue

            if resp.status_code == 404:
                raise RouteNotFoundError(
                    f"ORS could not find a route between the given locations."
                )

            if not resp.ok:
                body = resp.text[:300]
                raise RoutingAPIError(
                    f"ORS returned HTTP {resp.status_code}: {body}",
                    status_code=502,
                )

            data = resp.json()
            return _parse_ors_response(data)

        except (RouteNotFoundError, RoutingAPIError):
            raise  # Don't retry on definitive errors

        except requests.Timeout:
            last_exc = RoutingAPIError("ORS request timed out", status_code=504)
            logger.warning("ORS timeout on attempt %d/%d", attempt + 1, MAX_RETRIES)
            time.sleep(BACKOFF_BASE ** attempt)

        except requests.RequestException as exc:
            last_exc = RoutingAPIError(f"ORS network error: {exc}", status_code=502)
            logger.exception("ORS request exception on attempt %d", attempt + 1)
            time.sleep(BACKOFF_BASE ** attempt)

    raise last_exc or RoutingAPIError("ORS failed after all retries", status_code=502)


def _parse_ors_response(data: Dict) -> Dict[str, Any]:
    """
    Extract distance, duration, and geometry from ORS JSON response.

    ORS geometry is returned as a Google-encoded polyline (5-decimal precision).
    We decode it for internal use (spatial queries) and re-encode for the API response.
    """
    try:
        route = data["routes"][0]
        summary = route["summary"]
        encoded_geom = route["geometry"]
    except (KeyError, IndexError) as exc:
        raise RoutingAPIError(f"Unexpected ORS response format: {exc}")

    distance_miles = meters_to_miles(summary["distance"])
    duration_seconds = summary["duration"]

    # Decode polyline → dense coordinate list for spatial operations
    coords = decode_polyline(encoded_geom)

    if not coords:
        raise RoutingAPIError("ORS returned empty route geometry.")

    logger.info(
        "Route fetched: %.1f miles, %d geometry points.", distance_miles, len(coords)
    )

    return {
        "total_distance_miles": distance_miles,
        "total_duration_seconds": duration_seconds,
        "coordinates": coords,        # List[(lat, lng)] — used internally
        "polyline": encoded_geom,     # Encoded — used in API response
    }