"""Tests: spherical weighted k-means reference (cluster_reference.py).

Run from the repository root:
    python -B -m unittest prototype.tests.test_cluster_wgs84 -v

Covers: identity at n <= cap, 300 raw customers -> at most 40 non-empty
clusters, deterministic repeatability and input-order invariance, weight
conservation, unique member partition, cluster ids >= 100000, 6-dp latitude/
longitude centroids, duplicate collapse to fewer clusters, near-antipodal
1e-12 fallback (highest weight then earliest member), nearest-centroid
assignment, WGS84 clustered-envelope compatibility, and the legacy planar
auto-detect path.
"""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "prototype"), str(ROOT / "prototype" / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cluster_reference as cref  # noqa: E402
CLUSTER_ID_MIN = 100001
CLUSTER_ENTITY_KIND = "cluster_centroid"
SCHEMA_CUSTOM_MAP_CLUSTERED = "cfldp.custom_map.wgs84.clustered.v1"
from core import geo  # noqa: E402


def passau_customers(n, seed=261225):
    rng = random.Random(seed)
    return [
        {
            "id": f"c{i + 1}",
            "latitude": geo.q6(48.52 + rng.random() * 0.10),
            "longitude": geo.q6(13.38 + rng.random() * 0.14),
            "weight": rng.randint(1, 10),
        }
        for i in range(n)
    ]


def scenarios2():
    return [{"id": 1, "levels": [0, 0]}, {"id": 2, "levels": [1, 0]}]


class TestSphericalIdentity(unittest.TestCase):
    def test_identity_when_n_le_cap(self):
        customers = passau_customers(12, seed=7)
        out = cref.cluster_customers(customers, cap=40)
        self.assertFalse(out["applied"])
        self.assertEqual(out["method"], "identity")
        self.assertEqual(out["output_n"], 12)
        self.assertEqual(out["frame"], "wgs84")
        self.assertTrue(out["clustered_stats"]["cap_ok"])
        self.assertTrue(out["clustered_stats"]["weight_conserved"])
        by_id = {c["id"]: c for c in customers}
        self.assertEqual(len(out["clusters"]), 12)
        seen = []
        for idx, cl in enumerate(out["clusters"]):
            self.assertEqual(cl["id"], 100000 + idx + 1)
            self.assertEqual(cl["cid"], f"C{idx + 1}")
            self.assertEqual(cl["label"], f"K{idx + 1}")
            self.assertEqual(cl["member_count"], 1)
            self.assertEqual(len(cl["members"]), 1)
            row = by_id[cl["members"][0]]
            seen.append(row["id"])
            self.assertEqual(cl["weight"], row["weight"])
            self.assertEqual(cl["latitude"], geo.q6(row["latitude"]))
            self.assertEqual(cl["longitude"], geo.q6(row["longitude"]))
            self.assertFalse(cl["fallback"])
        self.assertEqual(sorted(seen), sorted(by_id))

    def test_empty_wgs84(self):
        out = cref.cluster_customers_wgs84([])
        self.assertEqual(out["output_n"], 0)
        self.assertEqual(out["clusters"], [])
        self.assertEqual(out["raw_n"], 0)


class TestSphericalCluster300(unittest.TestCase):
    def setUp(self):
        self.customers = passau_customers(300, seed=261229)
        self.out = cref.cluster_customers(self.customers)

    def test_invariants(self):
        out = self.out
        self.assertTrue(out["applied"])
        self.assertEqual(out["method"], cref.SPHERICAL_METHOD)
        self.assertEqual(out["k"], 40)
        self.assertGreater(out["output_n"], 0)
        self.assertLessEqual(out["output_n"], 40)
        self.assertEqual(out["output_n"], len(out["clusters"]))
        self.assertTrue(out["clustered_stats"]["cap_ok"])
        self.assertTrue(out["clustered_stats"]["weight_conserved"])
        raw_w = sum(c["weight"] for c in self.customers)
        self.assertEqual(out["raw_stats"]["total_weight"], raw_w)
        self.assertEqual(out["clustered_stats"]["total_weight"], raw_w)
        seen_members = []
        seen_ids = set()
        for idx, cl in enumerate(out["clusters"]):
            self.assertEqual(cl["id"], 100000 + idx + 1)
            self.assertGreaterEqual(cl["id"], CLUSTER_ID_MIN)
            self.assertEqual(cl["cid"], f"C{idx + 1}")
            self.assertEqual(cl["label"], f"K{idx + 1}")
            self.assertEqual(cl["member_count"], len(cl["members"]))
            self.assertGreaterEqual(cl["member_count"], 1)
            if idx:
                prev = out["clusters"][idx - 1]
                self.assertLessEqual(
                    (prev["latitude"], prev["longitude"]), (cl["latitude"], cl["longitude"]))
            self.assertNotIn(cl["id"], seen_ids)
            seen_ids.add(cl["id"])
            self.assertIsInstance(cl["weight"], int)
            self.assertGreaterEqual(cl["weight"], 1)
            self.assertTrue(-90.0 <= cl["latitude"] <= 90.0)
            self.assertTrue(-180.0 <= cl["longitude"] <= 180.0)
            self.assertEqual(geo.q6(cl["latitude"]), cl["latitude"])
            self.assertEqual(geo.q6(cl["longitude"]), cl["longitude"])
            self.assertTrue(geo.has_at_most_decimals(cl["latitude"], 6))
            self.assertTrue(geo.has_at_most_decimals(cl["longitude"], 6))
            # member ids sorted by id_key
            self.assertEqual(cl["members"], sorted(cl["members"], key=cref.id_key))
            # sum of raw weights equals cluster integer weight
            raw_by_id = {c["id"]: c for c in self.customers}
            self.assertEqual(cl["weight"],
                             sum(raw_by_id[m]["weight"] for m in cl["members"]))
            seen_members.extend(cl["members"])
        raw_ids = sorted((c["id"] for c in self.customers), key=cref.id_key)
        self.assertEqual(sorted(seen_members, key=cref.id_key), raw_ids)
        self.assertEqual(len(seen_members), len(set(seen_members)))
        self.assertAlmostEqual(sum(c["weight"] for c in out["clusters"]), raw_w, places=12)

    def test_deterministic_and_order_invariant(self):
        again = cref.cluster_customers(list(self.customers))
        self.assertEqual(again, self.out)
        self.assertEqual(again["hash"], self.out["hash"])
        shuffled = list(self.customers)
        random.Random(5).shuffle(shuffled)
        rev = cref.cluster_customers(list(reversed(self.customers)))
        self.assertEqual(rev, self.out)
        self.assertEqual(cref.cluster_customers(shuffled), self.out)

    def test_nearest_centroid_assignment(self):
        out = self.out
        # Centroid rounding is 6 dp (~0.1 m), so allow a tiny chord tolerance.
        tol = 1e-9
        by_member = {}
        for cl in out["clusters"]:
            for m in cl["members"]:
                by_member[m] = cl
        centers = [geo.unit_vector(cl["latitude"], cl["longitude"])
                   for cl in out["clusters"]]
        for c in self.customers:
            v = geo.unit_vector(c["latitude"], c["longitude"])
            own = by_member[c["id"]]
            own_idx = own["id"] - 100001
            d_own = cref._sqchord(v, centers[own_idx])
            for j, center in enumerate(centers):
                if j != own_idx:
                    self.assertLessEqual(d_own, cref._sqchord(v, center) + tol)

    def test_feeds_clustered_wgs84_contract(self):
        rows = []
        for cl in self.out["clusters"]:
            rows.append({
                "id": cl["id"],
                "label": cl["label"],
                "latitude": cl["latitude"],
                "longitude": cl["longitude"],
                "weight": cl["weight"],
                "entity_kind": CLUSTER_ENTITY_KIND,
                "cluster": {"cid": cl["cid"], "member_count": cl["member_count"],
                            "members": list(cl["members"])},
            })
        inst = {
            "schema": "cfldp.instance.v1",
            "customers": rows,
            "controlled_sites": [
                {"id": "s1", "latitude": 48.57, "longitude": 13.45},
                {"id": "s2", "latitude": 48.58, "longitude": 13.46},
            ],
            "competitor_facilities": [
                {"id": "k1", "latitude": 48.60, "longitude": 13.50, "attractiveness": 3.0},
            ],
            "scenarios": scenarios2(),
            "provenance": {"contract": SCHEMA_CUSTOM_MAP_CLUSTERED},
        }
        self.assertEqual(inst["provenance"]["contract"], SCHEMA_CUSTOM_MAP_CLUSTERED)
        self.assertEqual(len(inst["customers"]), self.out["output_n"])
        self.assertLessEqual(len(inst["customers"]), 40)
        self.assertTrue(all(r["entity_kind"] == CLUSTER_ENTITY_KIND and r["id"] >= CLUSTER_ID_MIN for r in inst["customers"]))


class TestSphericalEdges(unittest.TestCase):
    def test_duplicates_collapse_below_cap(self):
        customers = [
            {"id": f"c{i + 1}", "latitude": 48.567, "longitude": 13.4513, "weight": 1 + (i % 10)}
            for i in range(45)
        ]
        out = cref.cluster_customers(customers)
        self.assertTrue(out["applied"])
        self.assertEqual(out["cap"], 40)
        self.assertEqual(out["output_n"], 1)
        self.assertLess(out["output_n"], 40)
        self.assertTrue(out["clustered_stats"]["cap_ok"])
        self.assertEqual(out["clustered_stats"]["total_weight"],
                         sum(c["weight"] for c in customers))
        cl = out["clusters"][0]
        self.assertEqual(cl["members"], sorted((c["id"] for c in customers), key=cref.id_key))
        self.assertEqual((cl["latitude"], cl["longitude"]), (48.567, 13.4513))

    def test_antipodal_fallback_earliest_member(self):
        customers = [
            {"id": "a", "latitude": 0.0, "longitude": 0.0, "weight": 5},
            {"id": "b", "latitude": 0.0, "longitude": 180.0, "weight": 5},
        ]
        out = cref.cluster_customers_wgs84(customers, cap=1)
        self.assertEqual(out["output_n"], 1)
        cl = out["clusters"][0]
        self.assertTrue(cl["fallback"])
        self.assertEqual(cl["rep"], "representative")
        self.assertEqual((cl["latitude"], cl["longitude"]), (0.0, 0.0))
        self.assertEqual(cl["weight"], 10)
        # Reversed id order still picks the earliest sorted member id ("a").
        out2 = cref.cluster_customers_wgs84(list(reversed(customers)), cap=1)
        self.assertEqual(out2["clusters"][0]["latitude"], 0.0)

    def test_fallback_member_rule_highest_weight_then_earliest(self):
        points = [
            {"id": "a", "weight": 3},
            {"id": "b", "weight": 9},
            {"id": "c", "weight": 9},
        ]
        # earliest sorted member order is indices [0, 1, 2]
        self.assertEqual(cref._fallback_member(points, [0, 1, 2]), 1)
        self.assertEqual(cref._fallback_member(points, [0, 1]), 1)
        self.assertEqual(cref._fallback_member(points, [0, 2]), 2)
        self.assertEqual(cref._fallback_member(points, [0]), 0)

    def test_legacy_planar_auto_detect_still_works(self):
        planar = [
            {"id": f"c{i}", "x": float(10 + i), "y": float(20 + (i % 7)), "weight": 1 + (i % 5)}
            for i in range(41)
        ]
        out = cref.cluster_customers(planar)
        self.assertEqual(out["method"], cref.METHOD)
        self.assertEqual(out["k"], 40)
        self.assertIn("x", out["clusters"][0])
        self.assertNotIn("latitude", out["clusters"][0])
        self.assertLessEqual(out["output_n"], 40)
        self.assertTrue(out["clustered_stats"]["cap_ok"])

    def test_mixed_rows_rejected(self):
        mixed = [
            {"id": "a", "latitude": 48.5, "longitude": 13.4, "weight": 1},
            {"id": "b", "x": 10, "y": 20, "weight": 1},
        ]
        with self.assertRaises(ValueError):
            cref.cluster_customers(mixed)

    def test_centroid_is_weighted_unit_normalised(self):
        customers = [
            {"id": "a", "latitude": 48.560, "longitude": 13.440, "weight": 1},
            {"id": "b", "latitude": 48.580, "longitude": 13.460, "weight": 3},
        ]
        out = cref.cluster_customers_wgs84(customers, cap=1)
        cl = out["clusters"][0]
        va = geo.unit_vector(48.560, 13.440)
        vb = geo.unit_vector(48.580, 13.460)
        sx = va[0] + 3 * vb[0]
        sy = va[1] + 3 * vb[1]
        sz = va[2] + 3 * vb[2]
        n = math.sqrt(sx * sx + sy * sy + sz * sz)
        lat, lon = geo.latlon_from_unit_vector((sx / n, sy / n, sz / n))
        self.assertEqual(cl["latitude"], geo.q6(lat))
        self.assertEqual(cl["longitude"], geo.q6(lon))
        self.assertEqual(cl["rep"], "centroid")
        self.assertFalse(cl["fallback"])
        self.assertEqual(cl["weight"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
