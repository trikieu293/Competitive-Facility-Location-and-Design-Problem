#!/usr/bin/env python3
"""cluster_reference.py -- Python reference for deterministic weighted k-means
clustering on planar (0-100) and WGS84 spherical coordinates.

Implements: k = min(cap, n), identity when n <= cap, 8 fixed restarts seeded
mulberry32((261224 + 7919*r) mod 2^32), weighted k-means++ initialization,
Lloyd <=200 iterations, ties -> lowest cluster index, earliest restart on
inertia ties within 1e-9, sorted cluster ordering, ids 100000+index.
This is a deterministic local heuristic, not a global optimum.

Usage (run from the project root; use -B to avoid __pycache__):
    python -B prototype/tools/cluster_reference.py --self-check
    python -B prototype/tools/cluster_reference.py --input fixture.json [--cap 40] [--output out.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

CAP = 40
RESTARTS = 8
BASE_SEED = 261224
SEED_STEP = 7919
MAX_ITER = 200
ID_BASE = 100000
TIE_TOL = 1e-9
METHOD = "weighted_kmeans_fixed_seeds"
PROTO = Path(__file__).resolve().parent.parent

try:  # WGS84 helpers (prototype/core/geo.py); script runs may need PROTO on sys.path
    from core import geo as _geo
except Exception:  # pragma: no cover - only when run as a bare script
    if str(PROTO) not in sys.path:
        sys.path.insert(0, str(PROTO))
    from core import geo as _geo

SPHERICAL_METHOD = "weighted_kmeans_spherical_fixed_seeds"
SPHERICAL_ZERO_NORM_TOL = 1e-12


def id_key(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value), "")
    return (1, 0.0, str(value))


def r2(value):
    v = round(float(value), 2)
    return 0.0 if v == 0 else v


def sqdist(ax, ay, bx, by):
    dx = float(ax) - float(bx)
    dy = float(ay) - float(by)
    return dx * dx + dy * dy


def mulberry32(seed):
    state = [int(seed) & 0xFFFFFFFF]

    def rnd():
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = state[0]
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rnd


def weighted_pick(weights, rnd):
    total = float(sum(weights))
    if total <= 0:
        return 0
    r = rnd() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += float(w)
        if r < acc:
            return i
    return len(weights) - 1


def kmeans_pp_init(customers, k, rnd):
    n = len(customers)
    first = weighted_pick([c["weight"] for c in customers], rnd)
    centers = [(float(customers[first]["x"]), float(customers[first]["y"]))]
    chosen = {first}
    while len(centers) < k:
        wts = []
        for c in customers:
            d = min(sqdist(c["x"], c["y"], cx, cy) for cx, cy in centers)
            wts.append(float(c["weight"]) * d)
        if sum(wts) <= 0:
            nxt = None
            for i in range(n):
                if i not in chosen and (float(customers[i]["x"]), float(customers[i]["y"])) not in centers:
                    nxt = i
                    break
            if nxt is None:
                for i in range(n):
                    if i not in chosen:
                        nxt = i
                        break
            if nxt is None:
                break
        else:
            nxt = weighted_pick(wts, rnd)
        chosen.add(nxt)
        centers.append((float(customers[nxt]["x"]), float(customers[nxt]["y"])))
    return centers


def assign_nearest(customers, centers):
    assign = []
    m = len(centers)
    for c in customers:
        bj = 0
        bd = sqdist(c["x"], c["y"], centers[0][0], centers[0][1])
        for j in range(1, m):
            d = sqdist(c["x"], c["y"], centers[j][0], centers[j][1])
            if d < bd:
                bd = d
                bj = j
        assign.append(bj)
    return assign


def kmeans_run(customers, init_centers, max_iter=MAX_ITER):
    centers = [(float(x), float(y)) for x, y in init_centers]
    m = len(centers)
    assign = None
    iterations = 0
    for it in range(max_iter):
        iterations = it + 1
        new_assign = assign_nearest(customers, centers)
        W = [0.0] * m
        SX = [0.0] * m
        SY = [0.0] * m
        for c, j in zip(customers, new_assign):
            w = float(c["weight"])
            W[j] += w
            SX[j] += w * float(c["x"])
            SY[j] += w * float(c["y"])
        new_centers = []
        for j in range(m):
            if W[j] > 0:
                new_centers.append((SX[j] / W[j], SY[j] / W[j]))
            else:
                new_centers.append(centers[j])
        if assign == new_assign and centers == new_centers:
            break
        assign = new_assign
        centers = new_centers
    return centers, assign_nearest(customers, centers), iterations


def make_cluster(members, rep):
    W = sum(c["weight"] for c in members)
    if W:
        x = sum(float(c["weight"]) * float(c["x"]) for c in members) / float(W)
        y = sum(float(c["weight"]) * float(c["y"]) for c in members) / float(W)
    else:
        x = sum(float(c["x"]) for c in members) / float(len(members))
        y = sum(float(c["y"]) for c in members) / float(len(members))
    return {
        "members": sorted((c["id"] for c in members), key=id_key),
        "weight": W,
        "x": r2(x),
        "y": r2(y),
        "rep": rep,
    }


def finish_clusters(clusters):
    out = [dict(c) for c in clusters]
    for c in out:
        c["members"] = sorted(c["members"], key=id_key)
    out.sort(key=lambda c: (c["x"], c["y"], tuple(str(m) for m in c["members"])))
    finished = []
    for i, c in enumerate(out):
        finished.append({
            "cid": "C%d" % (i + 1),
            "id": ID_BASE + i + 1,
            "label": "K%d" % (i + 1),
            "members": c["members"],
            "member_count": len(c["members"]),
            "weight": c["weight"],
            "x": c["x"],
            "y": c["y"],
            "rep": c["rep"],
        })
    return finished


def canonical_cluster_string(clusters):
    parts = []
    for c in clusters:
        if "latitude" in c:
            parts.append("|".join([
                str(c["cid"]), str(c["id"]), str(c["label"]),
                format(float(c["latitude"]), ".6f"),
                format(float(c["longitude"]), ".6f"),
                str(c["weight"]), str(c["rep"]),
                ",".join(str(m) for m in c["members"]),
            ]))
        else:
            parts.append("|".join([
                str(c["cid"]), str(c["id"]), str(c["label"]),
                format(float(c["x"]), ".2f"), format(float(c["y"]), ".2f"),
                str(c["weight"]), str(c["rep"]),
                ",".join(str(m) for m in c["members"]),
            ]))
    return ";".join(parts)


def _fnv1a(text, seed):
    h = seed & 0xFFFFFFFF
    for ch in text:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def canonical_cluster_hash(clusters):
    s = canonical_cluster_string(clusters)
    return format(_fnv1a(s, 0x811C9DC5), "08x") + format(_fnv1a(s, 0x9E3779B9), "08x")


def _displacement_stats(customers, clusters):
    by_member = {}
    for cl in clusters:
        for m in cl["members"]:
            by_member[m] = cl
    acc_w = 0.0
    acc_wd2 = 0.0
    acc_wd = 0.0
    max_d = 0.0
    for c in customers:
        cl = by_member[c["id"]]
        dx = float(c["x"]) - float(cl["x"])
        dy = float(c["y"]) - float(cl["y"])
        d = math.sqrt(dx * dx + dy * dy)
        w = float(c["weight"])
        acc_w += w
        acc_wd2 += w * d * d
        acc_wd += w * d
        if d > max_d:
            max_d = d
    rms = math.sqrt(acc_wd2 / acc_w) if acc_w > 0 else 0.0
    return {
        "rms_displacement": rms, "wrms": rms,
        "max_displacement": max_d, "wmax": max_d,
        "weighted_mean_displacement": (acc_wd / acc_w) if acc_w > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# WGS84 spherical weighted k-means clustering
# ---------------------------------------------------------------------------
#
# Same deterministic policy as the planar reference (k = min(cap, n), identity
# when n <= cap, 8 fixed mulberry32 restarts, weighted k-means++ init, Lloyd
# <= 200 iterations, earliest restart on inertia ties within TIE_TOL, ties to
# the lower cluster index), but on the unit sphere:
#   * customers are unit vectors from (latitude, longitude);
#   * assignment/inertia use squared chord distance (= monotone in great-circle);
#   * centroid = s / ||s|| of the weighted vector sum s when ||s|| > 1e-12,
#     else the deterministic member representative: highest weight, then
#     earliest member in the existing sorted member order;
#   * centroids are converted back to lat/lon and quantised to 6 dp (q6);
#   * empty clusters are dropped, weights are integer sums, at most cap
#     non-empty clusters.

def _sqchord(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def _fallback_member(points, indices):
    """Highest weight, then earliest member in the sorted member order."""
    best = indices[0]
    best_w = points[best]["weight"]
    for idx in indices[1:]:
        w = points[idx]["weight"]
        if w > best_w:
            best = idx
            best_w = w
    return best


def _centroid_vector(points, vecs, indices):
    """Weighted vector-sum centroid; deterministic representative fallback."""
    sx = 0.0
    sy = 0.0
    sz = 0.0
    for idx in indices:
        w = float(points[idx]["weight"])
        v = vecs[idx]
        sx += w * v[0]
        sy += w * v[1]
        sz += w * v[2]
    n = math.sqrt(sx * sx + sy * sy + sz * sz)
    if n > SPHERICAL_ZERO_NORM_TOL:
        return (sx / n, sy / n, sz / n), "centroid", False
    fb = _fallback_member(points, indices)
    return vecs[fb], "representative", True


def kmeans_pp_init_wgs84(points, vecs, k, rnd):
    n = len(points)
    first = weighted_pick([p["weight"] for p in points], rnd)
    centers = [vecs[first]]
    chosen = {first}
    while len(centers) < k:
        wts = []
        for idx in range(n):
            d = min(_sqchord(vecs[idx], c) for c in centers)
            wts.append(float(points[idx]["weight"]) * d)
        if sum(wts) <= 0:
            nxt = None
            for idx in range(n):
                if idx not in chosen:
                    nxt = idx
                    break
            if nxt is None:
                break
        else:
            nxt = weighted_pick(wts, rnd)
        chosen.add(nxt)
        centers.append(vecs[nxt])
    return centers


def assign_nearest_wgs84(vecs, centers):
    assign = []
    m = len(centers)
    for v in vecs:
        bj = 0
        bd = _sqchord(v, centers[0])
        for j in range(1, m):
            d = _sqchord(v, centers[j])
            if d < bd:  # ties keep the lower cluster index
                bd = d
                bj = j
        assign.append(bj)
    return assign


def kmeans_run_wgs84(points, vecs, init_centers, max_iter=MAX_ITER):
    centers = list(init_centers)
    m = len(centers)
    assign = None
    iterations = 0
    for it in range(max_iter):
        iterations = it + 1
        new_assign = assign_nearest_wgs84(vecs, centers)
        groups = [[] for _ in range(m)]
        for idx, j in enumerate(new_assign):
            groups[j].append(idx)
        new_centers = []
        for j in range(m):
            if groups[j]:
                vec, _rep, _fb = _centroid_vector(points, vecs, groups[j])
                new_centers.append(vec)
            else:
                new_centers.append(centers[j])
        if assign == new_assign and centers == new_centers:
            break
        assign = new_assign
        centers = new_centers
    return centers, assign_nearest_wgs84(vecs, centers), iterations


def make_cluster_wgs84(points, vecs, indices):
    W = int(sum(points[idx]["weight"] for idx in indices))
    vec, rep, fallback = _centroid_vector(points, vecs, indices)
    lat, lon = _geo.latlon_from_unit_vector(vec)
    return {
        "members": sorted((points[idx]["id"] for idx in indices), key=id_key),
        "weight": W,
        "latitude": _geo.q6(lat),
        "longitude": _geo.q6(lon),
        "rep": rep,
        "fallback": bool(fallback),
    }


def finish_clusters_wgs84(clusters):
    out = [dict(c) for c in clusters]
    for c in out:
        c["members"] = sorted(c["members"], key=id_key)
    out.sort(key=lambda c: (c["latitude"], c["longitude"],
                            tuple(str(m) for m in c["members"])))
    finished = []
    for i, c in enumerate(out):
        finished.append({
            "cid": "C%d" % (i + 1),
            "id": ID_BASE + i + 1,
            "label": "K%d" % (i + 1),
            "members": c["members"],
            "member_count": len(c["members"]),
            "weight": c["weight"],
            "latitude": c["latitude"],
            "longitude": c["longitude"],
            "rep": c["rep"],
            "fallback": c["fallback"],
        })
    return finished


def _displacement_stats_wgs84(customers, clusters):
    by_member = {}
    for cl in clusters:
        for m in cl["members"]:
            by_member[m] = cl
    acc_w = 0.0
    acc_wd2 = 0.0
    acc_wd = 0.0
    max_d = 0.0
    for c in customers:
        cl = by_member[c["id"]]
        # Distances in km (Haversine); the planar reference reports grid units.
        d = _geo.haversine_km(float(c["latitude"]), float(c["longitude"]),
                              float(cl["latitude"]), float(cl["longitude"]))
        w = float(c["weight"])
        acc_w += w
        acc_wd2 += w * d * d
        acc_wd += w * d
        if d > max_d:
            max_d = d
    rms = math.sqrt(acc_wd2 / acc_w) if acc_w > 0 else 0.0
    return {
        "rms_displacement": rms, "wrms": rms,
        "max_displacement": max_d, "wmax": max_d,
        "weighted_mean_displacement": (acc_wd / acc_w) if acc_w > 0 else 0.0,
    }


def cluster_customers_wgs84(customers, cap=CAP):
    """Spherical weighted k-means on WGS84 rows (latitude/longitude)."""
    inp = sorted(list(customers), key=lambda c: id_key(c["id"]))
    n = len(inp)
    vecs = [_geo.unit_vector(float(c["latitude"]), float(c["longitude"])) for c in inp]
    raw_weight = sum(int(c["weight"]) for c in inp)
    if n == 0:
        return {
            "applied": False, "method": "identity", "cap": cap, "k": 0, "raw_n": 0,
            "output_n": 0, "clusters": [], "frame": "wgs84",
            "raw_stats": {"n": 0, "total_weight": 0},
            "clustered_stats": {"n": 0, "total_weight": 0, "weight_conserved": True, "cap_ok": True},
            "stats": {"selected_restart": None, "iterations": 0, "inertia": 0.0,
                      "rms_displacement": 0.0, "wrms": 0.0,
                      "max_displacement": 0.0, "wmax": 0.0,
                      "weighted_mean_displacement": 0.0},
            "approx": {"applied": False, "method": "identity", "k": 0, "cap": cap,
                       "raw_customer_count": 0, "output_customer_count": 0,
                       "weight_before": 0, "weight_after": 0,
                       "representative": "original", "rms_displacement": 0.0,
                       "max_displacement": 0.0, "seed_policy": None},
            "hash": canonical_cluster_hash([]),
        }
    if n <= cap:
        applied = False
        k = n
        clusters = finish_clusters_wgs84(
            [make_cluster_wgs84(inp, vecs, [idx]) for idx in range(n)])
        selected_restart, best_inertia, best_iterations = None, 0.0, 0
    else:
        applied = True
        k = min(cap, n)
        best = None
        for r in range(RESTARTS):
            rnd = mulberry32((BASE_SEED + SEED_STEP * r) & 0xFFFFFFFF)
            init = kmeans_pp_init_wgs84(inp, vecs, k, rnd)
            centers, assign, iterations = kmeans_run_wgs84(inp, vecs, init)
            inertia = 0.0
            for idx, j in enumerate(assign):
                inertia += float(inp[idx]["weight"]) * _sqchord(vecs[idx], centers[j])
            if best is None or inertia < best[0] - TIE_TOL:
                best = (inertia, assign, r, iterations)
        best_inertia, assign, selected_restart, best_iterations = best
        groups = {}
        for idx, j in enumerate(assign):
            groups.setdefault(j, []).append(idx)
        clusters = finish_clusters_wgs84(
            [make_cluster_wgs84(inp, vecs, groups[j]) for j in sorted(groups)])
    out_weight = sum(c["weight"] for c in clusters)
    ds = _displacement_stats_wgs84(inp, clusters)
    stats = {
        "selected_restart": selected_restart, "iterations": best_iterations,
        "inertia": best_inertia,
        "rms_displacement": ds["rms_displacement"], "wrms": ds["wrms"],
        "max_displacement": ds["max_displacement"], "wmax": ds["wmax"],
        "weighted_mean_displacement": ds["weighted_mean_displacement"],
    }
    approx = {
        "applied": applied, "method": SPHERICAL_METHOD if applied else "identity",
        "k": k, "cap": cap, "raw_customer_count": n,
        "output_customer_count": len(clusters),
        "weight_before": raw_weight, "weight_after": out_weight,
        "representative": "centroid" if applied else "original",
        "seed_policy": "mulberry32(261224+7919*r), r=0..7" if applied else None,
        "rms_displacement": ds["rms_displacement"], "max_displacement": ds["max_displacement"],
    }
    return {
        "applied": applied, "method": approx["method"], "cap": cap, "k": k,
        "raw_n": n, "output_n": len(clusters), "clusters": clusters,
        "frame": "wgs84",
        "raw_stats": {"n": n, "total_weight": raw_weight},
        "clustered_stats": {"n": len(clusters), "total_weight": out_weight,
                            "weight_conserved": abs(out_weight - raw_weight) < TIE_TOL,
                            "cap_ok": len(clusters) <= cap},
        "stats": stats, "approx": approx, "hash": canonical_cluster_hash(clusters),
    }


def cluster_customers(customers, cap=CAP):
    """Deterministic clustering; same result object shape as JS clusterCustomers().

    WGS84 rows (``latitude``/``longitude``) use spherical weighted k-means
    (:func:`cluster_customers_wgs84`).  Legacy planar rows (``x``/``y``) keep
    the earlier planar reference for internal backward compatibility only;
    mixed rows raise ``ValueError``.
    """
    customers = list(customers)
    geo_rows = [isinstance(c, dict) and ("latitude" in c or "longitude" in c)
                for c in customers]
    if any(geo_rows):
        if not all(geo_rows):
            raise ValueError("mixed WGS84 (latitude/longitude) and planar (x/y) customer rows")
        return cluster_customers_wgs84(customers, cap=cap)
    inp = sorted(list(customers), key=lambda c: id_key(c["id"]))
    n = len(inp)
    raw_weight = sum(c["weight"] for c in inp)
    if n == 0:
        return {
            "applied": False, "method": "identity", "cap": cap, "k": 0, "raw_n": 0, "output_n": 0, "clusters": [],
            "raw_stats": {"n": 0, "total_weight": 0},
            "clustered_stats": {"n": 0, "total_weight": 0, "weight_conserved": True, "cap_ok": True},
            "stats": {"selected_restart": None, "iterations": 0, "inertia": 0.0, "rms_displacement": 0.0, "wrms": 0.0,
                      "max_displacement": 0.0, "wmax": 0.0, "weighted_mean_displacement": 0.0},
            "approx": {"applied": False, "method": "identity", "k": 0, "cap": cap, "raw_customer_count": 0,
                       "output_customer_count": 0, "weight_before": 0, "weight_after": 0, "representative": "original",
                       "rms_displacement": 0.0, "max_displacement": 0.0, "seed_policy": None},
            "hash": canonical_cluster_hash([]),
        }
    if n <= cap:
        applied = False
        k = n
        clusters = finish_clusters([make_cluster([c], "original") for c in inp])
        selected_restart, best_inertia, best_iterations = None, 0.0, 0
    else:
        applied = True
        k = min(cap, n)
        best = None
        for r in range(RESTARTS):
            rnd = mulberry32((BASE_SEED + SEED_STEP * r) & 0xFFFFFFFF)
            init = kmeans_pp_init(inp, k, rnd)
            centers, assign, iterations = kmeans_run(inp, init)
            inertia = 0.0
            for c, j in zip(inp, assign):
                inertia += float(c["weight"]) * sqdist(c["x"], c["y"], centers[j][0], centers[j][1])
            if best is None or inertia < best[0] - TIE_TOL:
                best = (inertia, assign, r, iterations)
        best_inertia, assign, selected_restart, best_iterations = best
        groups = {}
        for c, j in zip(inp, assign):
            groups.setdefault(j, []).append(c)
        clusters = finish_clusters([make_cluster(groups[j], "centroid") for j in sorted(groups)])
    out_weight = sum(c["weight"] for c in clusters)
    ds = _displacement_stats(inp, clusters)
    stats = {
        "selected_restart": selected_restart, "iterations": best_iterations, "inertia": best_inertia,
        "rms_displacement": ds["rms_displacement"], "wrms": ds["wrms"],
        "max_displacement": ds["max_displacement"], "wmax": ds["wmax"],
        "weighted_mean_displacement": ds["weighted_mean_displacement"],
    }
    approx = {
        "applied": applied, "method": METHOD if applied else "identity", "k": k, "cap": cap,
        "raw_customer_count": n, "output_customer_count": len(clusters),
        "weight_before": raw_weight, "weight_after": out_weight,
        "representative": "centroid" if applied else "original",
        "seed_policy": "mulberry32(261224+7919*r), r=0..7" if applied else None,
        "rms_displacement": ds["rms_displacement"], "max_displacement": ds["max_displacement"],
    }
    return {
        "applied": applied, "method": approx["method"], "cap": cap, "k": k, "raw_n": n,
        "output_n": len(clusters), "clusters": clusters,
        "raw_stats": {"n": n, "total_weight": raw_weight},
        "clustered_stats": {"n": len(clusters), "total_weight": out_weight,
                            "weight_conserved": abs(out_weight - raw_weight) < TIE_TOL,
                            "cap_ok": len(clusters) <= cap},
        "stats": stats, "approx": approx, "hash": canonical_cluster_hash(clusters),
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def canonical_instance_path():
    return PROTO / "data" / "instances" / "cfldp_n80_s100.json"


def fixture_b_customers(n=90, seed=261224, site_count=12, competitor_count=5):
    """Synthetic 90-customer fixture (3 gaussian blobs + 15% uniform)."""
    import random
    rng = random.Random(seed)
    centers = [(20.0, 25.0), (78.0, 26.0), (51.0, 80.0)]
    coords = {}
    used = set()
    nodes = list(range(1, n + 1))
    n_clustered = int(n * 0.85)
    for i in nodes:
        if i <= n_clustered:
            cx, cy = centers[i % len(centers)]
            while True:
                x = int(round(rng.gauss(cx, 9.0)))
                y = int(round(rng.gauss(cy, 9.0)))
                x = max(1, min(99, x))
                y = max(1, min(99, y))
                if (x, y) not in used:
                    break
        else:
            while True:
                x = rng.randint(1, 99)
                y = rng.randint(1, 99)
                if (x, y) not in used:
                    break
        used.add((x, y))
        coords[i] = (x, y)
    weights = {i: rng.randint(1, 10) for i in nodes}
    potential = sorted(rng.sample(nodes, site_count))
    competitors = sorted(rng.sample(potential, competitor_count))
    competitor_set = set(competitors)
    controlled_set = set(j for j in potential if j not in competitor_set)
    customers = []
    for i in nodes:
        if i in competitor_set:
            role = "competitor"
        elif i in controlled_set:
            role = "controlled_candidate"
        else:
            role = "customer_only"
        customers.append({"id": i, "x": coords[i][0], "y": coords[i][1], "weight": weights[i], "role": role})
    return customers


def fixture_n41_grid():
    return [{"id": i + 1, "x": 1 + (i % 9) * 10, "y": 1 + (i // 9) * 10, "weight": 1 + (i % 3)} for i in range(41)]


def fixture_identical41():
    return [{"id": i + 1, "x": 42, "y": 42, "weight": 1 + (i % 5)} for i in range(41)]


def fixture_identity12():
    coords = [(5, 5), (5, 5), (50, 50), (50, 50), (95, 95), (10, 90), (90, 10), (20, 20), (60, 60), (70, 30), (30, 70), (80, 80)]
    ids = [3, 1, 2, 10, 4, 5, 6, 7, 8, 9, "c9", "x1"]
    return [{"id": ids[i], "x": coords[i][0], "y": coords[i][1], "weight": 1 + (i % 2)} for i in range(12)]


def self_check():
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))
        print("%s %s" % ("PASS" if cond else "FAIL", name))

    a = json.loads(canonical_instance_path().read_text(encoding="utf-8"))["customers"]
    r1 = cluster_customers(a)
    r2 = cluster_customers(a)
    check("fixture_a_repeat_equal", r1["hash"] == r2["hash"] and r1["clusters"] == r2["clusters"])
    import random
    perm = list(a)
    random.Random(261224).shuffle(perm)
    r3 = cluster_customers(perm)
    check("fixture_a_permutation_equal", r1["hash"] == r3["hash"] and r1["clusters"] == r3["clusters"])
    check("fixture_a_output_40", r1["output_n"] == 40 and r1["applied"])
    check("fixture_a_weight_conserved", r1["clustered_stats"]["weight_conserved"] and r1["raw_stats"]["total_weight"] == r1["clustered_stats"]["total_weight"])
    members = sorted(str(m) for c in r1["clusters"] for m in c["members"])
    check("fixture_a_partition", members == sorted(str(c["id"]) for c in a))
    b = fixture_b_customers()
    rb = cluster_customers(b)
    check("fixture_b_output_40", rb["output_n"] == 40 and rb["applied"])
    check("fixture_b_weight_conserved", rb["raw_stats"]["total_weight"] == rb["clustered_stats"]["total_weight"])
    n41 = cluster_customers(fixture_n41_grid())
    check("n41_grid_output_40", n41["output_n"] == 40 and n41["k"] == 40)
    ident = cluster_customers(fixture_identical41())
    check("identical41_single_cluster", ident["output_n"] == 1 and ident["clustered_stats"]["weight_conserved"] and len(ident["clusters"][0]["members"]) == 41)
    small = cluster_customers(fixture_identity12())
    check("identity12_no_clustering", (not small["applied"]) and small["output_n"] == 12 and small["method"] == "identity" and all(c["rep"] == "original" for c in small["clusters"]))
    check("hash_stable_known", r1["hash"] == cluster_customers(a)["hash"] and len(r1["hash"]) == 16)
    return all(ok for _, ok in checks)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deterministic weighted k-means clustering reference")
    ap.add_argument("--input", help="JSON file: list of customers or {customers:[...]}")
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--output", help="write result JSON here")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args(argv)
    if args.self_check:
        ok = self_check()
        print("SELF_CHECK", "OK" if ok else "FAILED")
        return 0 if ok else 1
    if args.input:
        doc = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
        customers = doc["customers"] if isinstance(doc, dict) else doc
        res = cluster_customers(customers, cap=args.cap)
        text = json.dumps(res, indent=1)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.path.insert(0, str(PROTO))
    sys.exit(main())
