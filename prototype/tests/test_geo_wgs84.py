"""Tests: WGS84 geodesy helpers (``core.geo``).

Run from the repository root:
    python -B -m unittest prototype.tests.test_geo_wgs84 -v

Covers: Earth radius constant, Haversine known values / symmetry / triangle
inequality / coincident / antipodal / poles, exact half-to-even ``q6`` (ties,
``-0`` normalisation, idempotence, 6-dp acceptance), decimal tolerance, unit
vectors and chord/great-circle ordering.  Deterministic seeded random inputs.
"""

from __future__ import annotations

import math
import random
import sys
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import geo  # noqa: E402


class TestConstants(unittest.TestCase):
    def test_frozen_constants(self):
        self.assertEqual(geo.EARTH_RADIUS_KM, 6371.0088)
        self.assertEqual(geo.Q6_DECIMALS, 6)
        self.assertEqual(geo.DISTANCE_UNIT_MIN_KM, 0.01)
        self.assertEqual(geo.DISTANCE_UNIT_MAX_KM, 1000.0)
        self.assertEqual(geo.DISTANCE_UNIT_DECIMALS, 3)
        self.assertEqual(geo.DEFAULT_DISTANCE_UNIT_KM, 1.0)
        self.assertEqual((geo.WGS84_LAT_MIN, geo.WGS84_LAT_MAX), (-90.0, 90.0))
        self.assertEqual((geo.WGS84_LON_MIN, geo.WGS84_LON_MAX), (-180.0, 180.0))


class TestHaversine(unittest.TestCase):
    def test_known_values(self):
        R = geo.EARTH_RADIUS_KM
        self.assertEqual(geo.haversine_km(48.5670, 13.4513, 48.5670, 13.4513), 0.0)
        one_deg_lon = R * math.pi / 180.0
        self.assertAlmostEqual(geo.haversine_km(0.0, 0.0, 0.0, 1.0), one_deg_lon, delta=1e-12)
        self.assertAlmostEqual(geo.haversine_km(0.0, 0.0, 1.0, 0.0), one_deg_lon, delta=1e-12)
        # Quarter meridian (equator to pole) and antipodes.
        self.assertAlmostEqual(geo.haversine_km(0.0, 0.0, 90.0, 0.0), R * math.pi / 2.0, delta=1e-9)
        self.assertAlmostEqual(geo.haversine_km(0.0, 0.0, 0.0, 180.0), R * math.pi, delta=1e-9)
        self.assertAlmostEqual(geo.haversine_km(0.0, 0.0, 0.0, -180.0), R * math.pi, delta=1e-9)
        # ~1 km at Passau latitude: 0.009 deg latitude.
        d = geo.haversine_km(48.5670, 13.4513, 48.5760, 13.4513)
        self.assertAlmostEqual(d, 1.001, delta=0.01)

    def test_poles_and_coincident(self):
        R = geo.EARTH_RADIUS_KM
        # Same pole with different longitudes: cos(lat) ~ 6e-17 so the exact
        # answer 0 is recovered up to ~1e-12 km.
        self.assertAlmostEqual(geo.haversine_km(90.0, 0.0, 90.0, 180.0), 0.0, delta=1e-9)
        self.assertAlmostEqual(geo.haversine_km(-90.0, 10.0, -90.0, -120.0), 0.0, delta=1e-9)
        self.assertAlmostEqual(geo.haversine_km(90.0, 0.0, -90.0, 0.0), R * math.pi, delta=1e-9)
        # Antimeridian same point (lon 180 == -180): exact up to ~1e-12 km.
        self.assertAlmostEqual(geo.haversine_km(0.0, 180.0, 0.0, -180.0), 0.0, delta=1e-9)
        self.assertEqual(geo.haversine_km(0.0, 180.0, 0.0, 180.0), 0.0)

    def test_symmetry_bound_triangle_random(self):
        rng = random.Random(261225)
        R = geo.EARTH_RADIUS_KM
        for _ in range(250):
            a = (rng.uniform(-90, 90), rng.uniform(-180, 180))
            b = (rng.uniform(-90, 90), rng.uniform(-180, 180))
            c = (rng.uniform(-90, 90), rng.uniform(-180, 180))
            dab = geo.haversine_km(a[0], a[1], b[0], b[1])
            dba = geo.haversine_km(b[0], b[1], a[0], a[1])
            self.assertEqual(dab, dba)  # exact symmetry
            self.assertTrue(math.isfinite(dab))
            self.assertGreaterEqual(dab, 0.0)
            self.assertLessEqual(dab, math.pi * R + 1e-9)
            dac = geo.haversine_km(a[0], a[1], c[0], c[1])
            dbc = geo.haversine_km(b[0], b[1], c[0], c[1])
            self.assertLessEqual(dac, dab + dbc + 1e-9)

    def test_haversine_pair_helper(self):
        d1 = geo.haversine_pair_km((48.567, 13.4513), (48.58, 13.47))
        d2 = geo.haversine_km(48.567, 13.4513, 48.58, 13.47)
        self.assertEqual(d1, d2)


class TestQ6(unittest.TestCase):
    def test_half_even_ties(self):
        self.assertEqual(geo.q6(1.0000005), 1.0)
        self.assertEqual(geo.q6(1.0000015), 1.000002)
        self.assertEqual(geo.q6(1.0000025), 1.000002)
        self.assertEqual(geo.q6(2.0000035), 2.000004)
        self.assertEqual(geo.q6(-1.0000005), -1.0)
        self.assertEqual(geo.q6(-1.0000015), -1.000002)
        self.assertEqual(geo.q6(0.0000005), 0.0)
        self.assertEqual(geo.q6(0.0000015), 0.000002)
        # Decimal inputs use the same exact quantiser.
        self.assertEqual(geo.q6(Decimal("1.0000005")), 1.0)
        self.assertEqual(geo.q6(Decimal("1.0000015")), 1.000002)

    def test_negative_zero_normalised(self):
        for value in (-0.0, -1e-9, -0.0000004, -0.0 * 5.0):
            out = geo.q6(value)
            self.assertEqual(out, 0.0)
            self.assertEqual(math.copysign(1.0, out), 1.0)
        self.assertEqual(geo.q6(-0.0000005), 0.0)
        self.assertEqual(geo.q6(-0.0000015), -0.000002)

    def test_idempotent_and_visible_on_6dp_grid(self):
        rng = random.Random(261226)
        for _ in range(500):
            x = rng.uniform(-180.0, 180.0)
            y = geo.q6(x)
            self.assertEqual(geo.q6(y), y)
            self.assertLessEqual(abs(y - x), 0.5e-6 + 1e-15)
            self.assertTrue(geo.has_at_most_decimals(y, 6))

    def test_accepts_at_most_decimals(self):
        for value in (48.123456, 13.4513, -90, 0, 180, -180.0, 48.1234560, 0.000001):
            self.assertTrue(geo.has_at_most_decimals(value, 6), value)
        for value in (48.1234567, 0.0000001, 1e-7, 13.4513000001, 1.0 + 1e-7):
            self.assertFalse(geo.has_at_most_decimals(value, 6), value)
        self.assertTrue(geo.has_at_most_decimals(1.234, 3))
        self.assertFalse(geo.has_at_most_decimals(1.2345, 3))

    def test_distance_unit_valid(self):
        for ok in (0.01, 0.5, 1, 1.0, 1.234, 999.999, 1000, 1000.0):
            self.assertTrue(geo.distance_unit_valid(ok), ok)
        for bad in (0.009, 0.0, -1.0, 1000.001, 1.2345, 10000, float("nan"),
                    float("inf"), "1", True, None):
            self.assertFalse(geo.distance_unit_valid(bad), bad)

    def test_q3_half_even(self):
        self.assertEqual(geo.q3(1.2345), 1.234)
        self.assertEqual(geo.q3(1.2355), 1.236)
        self.assertEqual(geo.q3(-0.0004), 0.0)


class TestUnitVectors(unittest.TestCase):
    def test_norm_and_roundtrip(self):
        rng = random.Random(261227)
        for _ in range(200):
            lat = rng.uniform(-90.0, 90.0)
            lon = rng.uniform(-180.0, 180.0)
            v = geo.unit_vector(lat, lon)
            self.assertAlmostEqual(geo.vector_norm(v), 1.0, delta=1e-15)
            lat2, lon2 = geo.latlon_from_unit_vector(v)
            self.assertAlmostEqual(lat2, lat, delta=1e-12)
            if abs(lat) < 89.999:
                self.assertAlmostEqual(lon2, lon, delta=1e-11)
        self.assertAlmostEqual(geo.unit_vector(90.0, 0.0)[2], 1.0, delta=1e-15)
        self.assertAlmostEqual(geo.unit_vector(0.0, 0.0)[0], 1.0, delta=1e-15)
        self.assertAlmostEqual(geo.unit_vector(0.0, 90.0)[1], 1.0, delta=1e-15)

    def test_chord_squared_matches_great_circle(self):
        R = geo.EARTH_RADIUS_KM
        rng = random.Random(261228)
        for _ in range(100):
            lat1, lon1 = rng.uniform(-90, 90), rng.uniform(-180, 180)
            lat2, lon2 = rng.uniform(-90, 90), rng.uniform(-180, 180)
            va = geo.unit_vector(lat1, lon1)
            vb = geo.unit_vector(lat2, lon2)
            chord2 = geo.scaled_chord_sq(*va, *vb)
            theta = geo.haversine_km(lat1, lon1, lat2, lon2) / R
            expected = 4.0 * math.sin(theta / 2.0) ** 2
            self.assertAlmostEqual(chord2, expected, delta=1e-12)

    def test_zero_vector_raises(self):
        with self.assertRaises(ValueError):
            geo.latlon_from_unit_vector((0.0, 0.0, 0.0))

    def test_coordinate_in_range(self):
        self.assertTrue(geo.coordinate_in_range(48.567, 13.4513))
        self.assertTrue(geo.coordinate_in_range(-90, 180))
        self.assertTrue(geo.coordinate_in_range(90, -180))
        for bad in ((90.1, 0), (-90.1, 0), (0, 180.1), (0, -180.1),
                    (float("nan"), 0), (0, float("inf"))):
            self.assertFalse(geo.coordinate_in_range(*bad), bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
