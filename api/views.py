"""
views.py — REST API views for the fuel route optimizer.

Single endpoint: POST /route/

Error mapping:
  GeocodingError          → HTTP 400 (invalid location)
  RouteNotFoundError      → HTTP 404 (routing API couldn't find a route)
  RouteInfeasibleError    → HTTP 422 (no stations to bridge the route)
  RoutingAPIError         → HTTP 502 (upstream API failure)
  ValidationError         → HTTP 400 (bad request body, handled by DRF)
  Unexpected exceptions   → HTTP 500 (logged; generic message returned)
"""

import logging
import time

from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework.views import exception_handler as drf_exception_handler

from api.serializers import RouteRequestSerializer, RouteResponseSerializer
from services.routing_service import (
    GeocodingError,
    RouteNotFoundError,
    RoutingAPIError,
    get_route,
)
from services.fuel_optimizer import RouteInfeasibleError, compute_optimal_route

logger = logging.getLogger(__name__)


def custom_exception_handler(exc, context):
    """
    Override DRF's default exception handler to add error detail structure.

    All error responses follow the shape:
      {"error": "short_code", "detail": "human-readable message"}
    """
    response = drf_exception_handler(exc, context)
    if response is not None:
        response.data = {
            "error": "validation_error",
            "detail": response.data,
        }
    return response


class APIIndexView(APIView):
    def get(self, request: Request) -> Response:
        return Response(
            {
                "message": "Fuel Route Optimizer API",
                "endpoints": {
                    "route": {
                        "method": "POST",
                        "path": "/route/",
                        "body": {"start": "string", "end": "string"},
                    }
                },
            }
        )


class RouteView(APIView):
    """
    POST /route/

    Accepts start and end locations (US cities/addresses), returns the
    optimal fuelling plan for a vehicle with 500-mile range and 10 MPG.

    Request body:
        {"start": "New York, NY", "end": "Los Angeles, CA"}

    Response:
        {
          "total_cost": 142.80,
          "total_distance_miles": 2790.5,
          "stops": [
            {
              "location": "Flying J, Zanesville, OH",
              "price": 3.459,
              "fuel_added": 50.0,
              "cost": 172.95,
              "coordinates": [39.944, -81.998],
              "miles_from_start": 498.2
            },
            ...
          ],
          "route": {
            "polyline": "_p~iF~ps|U_ulLnnqC_mqNvxq`@"
          }
        }
    """

    def post(self, request: Request) -> Response:
        t_start = time.perf_counter()

        # ── 1. Validate request ───────────────────────────────────────────────
        serializer = RouteRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {"error": "invalid_request", "detail": serializer.errors},
                status=status.HTTP_400_BAD_REQUEST,
            )

        start_loc: str = serializer.validated_data["start"]
        end_loc: str = serializer.validated_data["end"]

        logger.info("Route request: '%s' → '%s'", start_loc, end_loc)

        try:
            # ── 2. Fetch route (geocode + ORS call) ───────────────────────────
            route = get_route(start_loc, end_loc)

            # ── 3. Compute optimal fuel stops ─────────────────────────────────
            result = compute_optimal_route(
                route_coords=route["coordinates"],
                total_distance_miles=route["total_distance_miles"],
            )

        except GeocodingError as exc:
            logger.warning("Geocoding failed: %s", exc)
            return Response(
                {"error": "invalid_location", "detail": str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        except RouteNotFoundError as exc:
            logger.warning("Route not found: %s", exc)
            return Response(
                {"error": "route_not_found", "detail": str(exc)},
                status=status.HTTP_404_NOT_FOUND,
            )

        except RouteInfeasibleError as exc:
            logger.warning("Route infeasible: %s", exc)
            return Response(
                {"error": "route_infeasible", "detail": str(exc)},
                status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        except RoutingAPIError as exc:
            logger.error("Routing API error (status=%s): %s", exc.status_code, exc)
            return Response(
                {"error": "upstream_api_failure", "detail": str(exc)},
                status=exc.status_code,
            )

        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error processing route request: %s", exc)
            return Response(
                {"error": "internal_error", "detail": "An unexpected error occurred."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        # ── 4. Serialise and return ───────────────────────────────────────────
        response_data = {
            "total_cost": result.total_cost_usd,
            "total_distance_miles": route["total_distance_miles"],
            "stops": result.stops,
            "polyline": route["polyline"],
        }
        out = RouteResponseSerializer(response_data)

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "Route '%s'→'%s' completed: %d stops, $%.2f, %.0fms",
            start_loc, end_loc, len(result.stops), result.total_cost_usd, elapsed_ms,
        )

        return Response(out.data, status=status.HTTP_200_OK)