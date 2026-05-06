"""
tests/test_optimizer.py — Unit tests for the fuel optimisation logic.

Run with: python manage.py test tests
"""

import os
import sys
import unittest
from dataclasses import dataclass
from typing import List, Tuple
from unittest.mock import patch, MagicMock

# Bootstrap Django settings before importing project modules
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "fuel_route.settings")

import django
django.setup()

import pandas as pd
from django.test import TestCase, override_settings

from services.geo_utils import (
    haversine,
    decode_polyline,
    encode_polyline,
    sample_route_points,
    bounding_box,
    meters_to_miles,
)
from services.fuel_optimizer import (
    optimize_fuel_stops,
    RouteInfeasibleError,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_stations(data: List[dict]) -> pd.DataFrame:
    """Build a stations DataFrame ready for optimize_fuel_stops."""
    defaults = {"name": "Station", "city": "City", "state": "ST"}
    rows = [{**defaults, **d} for d in data]
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# geo_utils tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHaversine(unittest.TestCase):

    def test_same_point_is_zero(self):
        self.assertAlmostEqual(haversine(40.0, -74.0, 40.0, -74.0), 0.0, places=6)

    def test_nyc_to_la_approx(self):
        # NYC to LA is ~2,445 miles
        dist = haversine(40.7128, -74.0060, 34.0522, -118.2437)
        self.assertGreater(dist, 2400)
        self.assertLess(dist, 2500)

    def test_symmetry(self):
        d1 = haversine(41.0, -87.0, 38.0, -77.0)
        d2 = haversine(38.0, -77.0, 41.0, -87.0)
        self.assertAlmostEqual(d1, d2, places=6)

    def test_short_distance(self):
        # ~69 miles for 1 degree latitude change
        dist = haversine(40.0, -74.0, 41.0, -74.0)
        self.assertAlmostEqual(dist, 69.0, delta=1.0)


class TestPolylineCodec(unittest.TestCase):

    def test_round_trip(self):
        original = [(38.5, -120.2), (40.7, -120.95), (43.252, -126.453)]
        encoded = encode_polyline(original)
        decoded = decode_polyline(encoded)
        for (olat, olng), (dlat, dlng) in zip(original, decoded):
            self.assertAlmostEqual(olat, dlat, places=4)
            self.assertAlmostEqual(olng, dlng, places=4)

    def test_known_encoding(self):
        # Standard test vector from Google's documentation
        coords = decode_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@")
        self.assertEqual(len(coords), 3)
        self.assertAlmostEqual(coords[0][0], 38.5, places=1)
        self.assertAlmostEqual(coords[0][1], -120.2, places=1)


class TestRouteSampling(unittest.TestCase):

    def test_includes_first_and_last(self):
        coords = [(lat, -90.0) for lat in range(100)]
        sampled = sample_route_points(coords, interval_miles=1000)
        self.assertEqual(sampled[0], coords[0])
        self.assertEqual(sampled[-1], coords[-1])

    def test_empty_input(self):
        self.assertEqual(sample_route_points([]), [])

    def test_single_point(self):
        coords = [(40.0, -74.0)]
        sampled = sample_route_points(coords, interval_miles=50)
        self.assertEqual(sampled, coords)


class TestBoundingBox(unittest.TestCase):

    def test_buffer_expands_box(self):
        coords = [(40.0, -80.0), (41.0, -79.0)]
        min_lat, max_lat, min_lng, max_lng = bounding_box(coords, buffer_miles=0)
        min_lat_b, max_lat_b, min_lng_b, max_lng_b = bounding_box(coords, buffer_miles=10)
        self.assertLess(min_lat_b, min_lat)
        self.assertGreater(max_lat_b, max_lat)
        self.assertLess(min_lng_b, min_lng)
        self.assertGreater(max_lng_b, max_lng)


class TestMetersToMiles(unittest.TestCase):
    def test_conversion(self):
        self.assertAlmostEqual(meters_to_miles(1609.34), 1.0, places=2)
        self.assertAlmostEqual(meters_to_miles(0), 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Fuel optimizer tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGreedyOptimizer(TestCase):

    def _run(self, stations_data, total_miles):
        df = make_stations(stations_data)
        return optimize_fuel_stops(df, total_miles)

    # ── Core greedy behaviour ─────────────────────────────────────────────────

    def test_no_stops_needed_short_trip(self):
        """Trip fits in one full tank — no stops needed."""
        stations = [
            {"dist_from_start": 100, "price": 3.5, "latitude": 39.0, "longitude": -80.0},
        ]
        result = self._run(stations, total_miles=400)
        self.assertEqual(len(result.stops), 0)
        self.assertEqual(result.total_cost_usd, 0.0)

    def test_one_stop_required(self):
        """Single stop midway through a 600-mile route."""
        stations = [
            {"dist_from_start": 300, "price": 3.0, "latitude": 39.0, "longitude": -80.0},
        ]
        result = self._run(stations, total_miles=600)
        self.assertEqual(len(result.stops), 1)
        stop = result.stops[0]
        # After 300 miles from full 50-gal tank, we have 50 - 300/10 = 20 gal.
        # Need 300 more miles = 30 gallons. Buy 30 gal at $3.00 = $90.
        self.assertAlmostEqual(stop.fuel_added_gallons, 30.0, places=1)
        self.assertAlmostEqual(result.total_cost_usd, 90.0, places=1)

    def test_fill_up_when_cheapest(self):
        """Fill to max when current is cheapest in full range."""
        stations = [
            {"dist_from_start": 250, "price": 2.5, "latitude": 39.0, "longitude": -80.0},
            {"dist_from_start": 400, "price": 3.5, "latitude": 40.0, "longitude": -81.0},
        ]
        result = self._run(stations, total_miles=700)
        # At mile 250: price $2.50 is cheapest within 500 miles.
        # Fill up completely. After 250 miles: tank = 50 - 25 = 25 gal → add 25 gal.
        first_stop = result.stops[0]
        self.assertAlmostEqual(first_stop.fuel_added_gallons, 25.0, places=1)

    def test_buy_minimum_when_cheaper_ahead(self):
        """Only buy enough to reach cheaper station ahead."""
        stations = [
            {"dist_from_start": 100, "price": 4.0, "latitude": 39.0, "longitude": -80.0},
            {"dist_from_start": 200, "price": 2.5, "latitude": 40.0, "longitude": -81.0},
        ]
        result = self._run(stations, total_miles=600)
        # At mile 100 (price $4.0): cheaper station at mile 200.
        # Tank after 100 miles: 50 - 10 = 40 gal. Need 10 gal to go 100 miles. Already have 40 → add 0.
        # So we skip buying at expensive station and go directly to cheap one.
        first_stop = result.stops[0]
        self.assertEqual(first_stop.price, 2.5)  # Should hit cheap station first or skip expensive

    def test_infeasible_gap(self):
        """Raise RouteInfeasibleError when gap exceeds vehicle range."""
        stations = [
            {"dist_from_start": 600, "price": 3.0, "latitude": 39.0, "longitude": -80.0},
        ]
        with self.assertRaises(RouteInfeasibleError):
            self._run(stations, total_miles=1000)

    def test_infeasible_no_stations(self):
        """Raise RouteInfeasibleError when no stations at all."""
        with self.assertRaises(RouteInfeasibleError):
            self._run([], total_miles=600)

    def test_multiple_stops_long_route(self):
        """Multi-stop route: verify stop count and total cost are plausible."""
        # New York to LA ~2800 miles needs 5-6 stops
        stations = [
            {"dist_from_start": 450, "price": 3.2, "latitude": 39.9, "longitude": -78.4},
            {"dist_from_start": 900, "price": 3.0, "latitude": 39.8, "longitude": -83.0},
            {"dist_from_start": 1350, "price": 2.9, "latitude": 39.7, "longitude": -87.6},
            {"dist_from_start": 1800, "price": 2.8, "latitude": 39.6, "longitude": -93.0},
            {"dist_from_start": 2250, "price": 3.1, "latitude": 38.5, "longitude": -100.0},
            {"dist_from_start": 2700, "price": 3.4, "latitude": 35.0, "longitude": -110.0},
        ]
        result = self._run(stations, total_miles=2800)
        self.assertGreater(len(result.stops), 0)
        # Minimum cost: ~280 gallons total at avg ~$3.07 ≈ $860
        self.assertGreater(result.total_cost_usd, 500)
        self.assertLess(result.total_cost_usd, 1500)

    def test_cost_accuracy(self):
        """Verify cost = fuel_added × price for each stop."""
        stations = [
            {"dist_from_start": 300, "price": 3.0, "latitude": 39.0, "longitude": -80.0},
            {"dist_from_start": 700, "price": 3.5, "latitude": 40.0, "longitude": -85.0},
        ]
        result = self._run(stations, total_miles=900)
        for stop in result.stops:
            expected_cost = round(stop.fuel_added_gallons * stop.price, 2)
            self.assertAlmostEqual(stop.cost_usd, expected_cost, places=1)

    def test_total_cost_sum_of_stops(self):
        """total_cost_usd should equal sum of individual stop costs."""
        stations = [
            {"dist_from_start": 200, "price": 2.9, "latitude": 39.0, "longitude": -80.0},
            {"dist_from_start": 600, "price": 3.2, "latitude": 40.0, "longitude": -85.0},
        ]
        result = self._run(stations, total_miles=900)
        expected_total = round(sum(s.cost_usd for s in result.stops), 2)
        self.assertAlmostEqual(result.total_cost_usd, expected_total, delta=0.05)


# ─────────────────────────────────────────────────────────────────────────────
# API integration test
# ─────────────────────────────────────────────────────────────────────────────

class TestRouteAPIValidation(TestCase):
    """
    Tests that don't require ORS — validate request handling and error codes.
    """

    def test_missing_start(self):
        from rest_framework.test import APIClient
        client = APIClient()
        resp = client.post("/route/", {"end": "Chicago"}, format="json")
        self.assertEqual(resp.status_code, 400)

    def test_missing_end(self):
        from rest_framework.test import APIClient
        client = APIClient()
        resp = client.post("/route/", {"start": "New York"}, format="json")
        self.assertEqual(resp.status_code, 400)

    def test_same_start_and_end(self):
        from rest_framework.test import APIClient
        client = APIClient()
        resp = client.post("/route/", {"start": "Chicago", "end": "Chicago"}, format="json")
        self.assertEqual(resp.status_code, 400)

    def test_empty_body(self):
        from rest_framework.test import APIClient
        client = APIClient()
        resp = client.post("/route/", {}, format="json")
        self.assertEqual(resp.status_code, 400)

    def test_get_not_allowed(self):
        from rest_framework.test import APIClient
        client = APIClient()
        resp = client.get("/route/")
        self.assertEqual(resp.status_code, 405)


if __name__ == "__main__":
    unittest.main()