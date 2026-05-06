"""
serializers.py — DRF serializers for request validation and response shaping.

We keep serializers thin: they validate structure and types.
Business logic lives in services/.
"""

from rest_framework import serializers


class RouteRequestSerializer(serializers.Serializer):
    """
    Validates the POST /route/ request body.

    Both fields are required non-empty strings. We intentionally keep
    validation broad here — geocoding will raise a descriptive error
    if a location doesn't resolve, which we surface as HTTP 400.
    """

    start = serializers.CharField(
        max_length=256,
        allow_blank=False,
        trim_whitespace=True,
        help_text="Starting location within the USA (e.g. 'New York, NY')",
    )
    end = serializers.CharField(
        max_length=256,
        allow_blank=False,
        trim_whitespace=True,
        help_text="Destination within the USA (e.g. 'Chicago, IL')",
    )

    def validate(self, data):
        if data["start"].lower() == data["end"].lower():
            raise serializers.ValidationError(
                "Start and end locations must be different."
            )
        return data


class FuelStopSerializer(serializers.Serializer):
    """Represents a single fuel stop in the response."""

    location = serializers.SerializerMethodField()
    price = serializers.FloatField()
    fuel_added = serializers.FloatField(source="fuel_added_gallons")
    cost = serializers.FloatField(source="cost_usd")
    coordinates = serializers.SerializerMethodField()
    miles_from_start = serializers.FloatField(source="dist_from_start_miles")

    def get_location(self, obj) -> str:
        parts = [obj.name]
        if obj.city:
            parts.append(obj.city)
        if obj.state:
            parts.append(obj.state)
        return ", ".join(filter(None, parts))

    def get_coordinates(self, obj) -> list:
        return [obj.latitude, obj.longitude]


class RouteResponseSerializer(serializers.Serializer):
    """
    Full API response shape.

    Why encoded polyline over GeoJSON for the route geometry?
    ─────────────────────────────────────────────────────────
    Encoded polyline: ~4 bytes per coordinate pair (ASCII).
    GeoJSON coordinates: ~18 bytes per pair (JSON array with floats).
    A 1,000-point route: ~4KB vs ~18KB → 4.5× smaller payload.

    Trade-off: encoded polyline requires a client-side decoder.
    All major mapping libraries (Google Maps JS, Mapbox, Leaflet via plugin)
    have native or one-liner decoders. For a backend-only API serving
    mapping clients, encoded polyline is the right choice.

    If this API were consumed by non-mapping clients (analytics, etc.),
    we'd expose GeoJSON instead.
    """

    total_cost = serializers.FloatField()
    total_distance_miles = serializers.FloatField()
    stops = FuelStopSerializer(many=True)
    route = serializers.SerializerMethodField()

    def get_route(self, obj) -> dict:
        return {"polyline": obj["polyline"]}