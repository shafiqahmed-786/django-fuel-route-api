"""
geo_utils.py — Spatial helper functions.

All distance calculations use the Haversine formula (great-circle distance).
Error margin vs. true geodesic is <0.5% for distances under 500 miles — acceptable.
"""

import math
from typing import List, Tuple

EARTH_RADIUS_MILES = 3958.8

# Type alias for coordinates
Coord = Tuple[float, float]  # (lat, lng)


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Return the great-circle distance in miles between two WGS-84 points.

    Haversine is numerically stable for small distances (unlike the spherical
    law of cosines) and fast enough for our use case (no trig look-up tables needed).
    """
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(min(a, 1.0)))  # clamp for FP safety


def decode_polyline(encoded: str) -> List[Coord]:
    """
    Decode a Google-format encoded polyline string to a list of (lat, lng) tuples.

    ORS returns geometry as an encoded polyline by default. Decoding here gives
    us raw coordinates for spatial operations without pulling in a heavy library.
    """
    coords: List[Coord] = []
    index = 0
    n = len(encoded)
    lat = lng = 0

    while index < n:
        # Decode latitude, then longitude
        for is_lng in (False, True):
            shift = result = 0
            while True:
                b = ord(encoded[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if is_lng:
                lng += delta
            else:
                lat += delta
        coords.append((lat / 1e5, lng / 1e5))

    return coords


def encode_polyline(coords: List[Coord]) -> str:
    """
    Encode a list of (lat, lng) tuples to a Google-format encoded polyline string.

    Why encoded polyline over GeoJSON?
    - Payload size: encoded polyline is ~5× smaller than GeoJSON for the same route.
    - For a 1,000-point route: ~3KB vs ~15KB.
    - Widely supported by mapping libraries (Google Maps, Leaflet via plugin).
    - Downside: not human-readable. GeoJSON is better for debugging.
    """
    output = []
    prev_lat = prev_lng = 0

    for lat, lng in coords:
        for value, prev in [(lat, prev_lat), (lng, prev_lng)]:
            delta = round(value * 1e5) - round(prev * 1e5)
            delta <<= 1
            if delta < 0:
                delta = ~delta
            while delta >= 0x20:
                output.append(chr((0x20 | (delta & 0x1F)) + 63))
                delta >>= 5
            output.append(chr(delta + 63))
        prev_lat = lat
        prev_lng = lng

    return "".join(output)


def sample_route_points(coords: List[Coord], interval_miles: float = 50.0) -> List[Coord]:
    """
    Downsample a dense route geometry to one point every ~interval_miles.

    Purpose: We don't need to query the KDTree at every GPS point (could be
    thousands). Sampling every 50 miles gives sufficient coverage for a 10-mile
    corridor query while reducing KDTree queries by 10–50×.

    Always includes the first and last point.
    """
    if not coords:
        return []

    sampled = [coords[0]]
    accumulated = 0.0

    for i in range(1, len(coords)):
        dist = haversine(coords[i - 1][0], coords[i - 1][1], coords[i][0], coords[i][1])
        accumulated += dist
        if accumulated >= interval_miles:
            sampled.append(coords[i])
            accumulated = 0.0

    if sampled[-1] != coords[-1]:
        sampled.append(coords[-1])

    return sampled


def bounding_box(coords: List[Coord], buffer_miles: float) -> Tuple[float, float, float, float]:
    """
    Return (min_lat, max_lat, min_lng, max_lng) with a buffer in miles.

    Used for a fast rectangular pre-filter before Haversine refinement.
    A bounding box check is O(1) per station — far cheaper than Haversine.

    Buffer conversion:
    - 1° latitude  ≈ 69 miles (constant)
    - 1° longitude ≈ 69 * cos(lat) miles (varies; we use the route midpoint)
    """
    lats = [c[0] for c in coords]
    lngs = [c[1] for c in coords]
    mid_lat = math.radians((min(lats) + max(lats)) / 2)

    lat_buf = buffer_miles / 69.0
    lng_buf = buffer_miles / (69.0 * math.cos(mid_lat) + 1e-9)  # avoid div-by-zero

    return (
        min(lats) - lat_buf,
        max(lats) + lat_buf,
        min(lngs) - lng_buf,
        max(lngs) + lng_buf,
    )


def distance_point_to_segment(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> float:
    """
    Return the minimum Euclidean distance from point P to segment AB.

    Used in approximate corridor filtering (flat-earth approximation is fine
    for segments under ~50 miles — error < 0.1%).
    """
    dx, dy = bx - ax, by - ay
    if dx == dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def meters_to_miles(meters: float) -> float:
    return meters * 0.000621371