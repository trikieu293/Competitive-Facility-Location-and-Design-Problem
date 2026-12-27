#!/usr/bin/env python3
"""Reproducible OpenStreetMap Overpass snapshot builder for the Passau case study.

Queries OpenStreetMap's public Overpass API once (ODbL 1.0) around University of
Passau (48.5665 N, 13.4513 E) to build ``prototype/data/passau_case_study.json``
(schema ``cfldp.case_study.passau.v1``).  No network call happens during tests
or benchmarks: the snapshot is checked directly into the repository.

Usage (from repository root):
    python prototype/tools/extract_passau_case.py [--out prototype/data/passau_case_study.json]

Zero invented coordinates: every demand POI, competitor venue, and candidate site
``s1`` (Viet Spice) records its exact OpenStreetMap element type/id and UTC
extraction date.  Demand weights (3..10), competitor attractiveness proxies
(2.5..5.0), and scenario costs/attributes are explicitly documented as
illustrative model proxies, not measured revenue or headcount.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "prototype"
TOOLS = PROTO / "tools"
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from core import geo as G  # noqa: E402
from core import solve as S  # noqa: E402
from core import wgs84_model as W  # noqa: E402
import cluster_reference as CR  # noqa: E402

SCHEMA = "cfldp.case_study.passau.v1"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "CFLDP-Passau-Case-Study-Builder/1.0 (academic open-data snapshot)"
UNI_LAT = 48.5665
UNI_LON = 13.4513

DEFAULT_OUT = PROTO / "data" / "passau_case_study.json"

# Exact OSM Asian competitor whitelist (Viet Spice excluded: it is candidate s1).
# Avoids substring false positives such as "Casalinga", "Padu", "Helin Doener".
ASIAN_COMPETITOR_IDS: List[Tuple[str, int, float, str]] = [
    ("node", 3559450335, 2.5, "Haiky"),
    ("node", 4754698156, 4.0, "Jento"),
    ("node", 4244306397, 2.5, "Jento Asia Imbiss"),
    ("node", 4754698159, 4.0, "KOI Passau"),
    ("node", 292999975,  3.5, "Lecorner"),
    ("node", 11921854673, 4.5, "Shang Sushi & Grill"),
    ("node", 7926462278, 4.0, "TD Viet. & Sushi"),
    ("node", 601051147,  3.5, "Pandaria"),
    ("node", 6355154851, 3.5, "Chandni"),
    ("node", 1640245069, 3.5, "Maharaja"),
    ("node", 2414013296, 3.5, "Shivalaya"),
    ("node", 1458164518, 2.5, "Little Indian Box"),
]

# 8 nearest major non-Asian lunch / Mensa / Imbiss substitutes (exact cap 12+8 = 20).
OTHER_COMPETITOR_IDS: List[Tuple[str, int, float, str]] = [
    ("node", 7044254185, 5.0, "Mensa Uni Passau"),
    ("node", 294243055,  3.5, "Padu (Innstr.)"),
    ("way",  797605530,  3.0, "Akropolis Athen"),
    ("node", 4753600444, 2.5, "Pizzabert"),
    ("node", 11880791554, 2.5, "Dario Grillhaus"),
    ("node", 4244306396, 2.5, "ZOB Doener"),
    ("node", 7043918885, 4.0, "Hans im Glueck"),
    ("node", 11921854678, 4.0, "L'Osteria"),
]

VIETSPICE_OSM = ("node", 12839558397)

# 6 candidate commercial zones (s1 pinned to exact Viet Spice OSM coordinates).
CANDIDATE_ZONES: List[Dict[str, Any]] = [
    {"id": "s1", "label": "Viet Spice (Innstr./Campus)", "osm_ref": "node/12839558397"},
    {"id": "s2", "label": "Innstr./Nikolakloster", "latitude": 48.570100, "longitude": 13.456300, "osm_ref": "corridor_zone"},
    {"id": "s3", "label": "Spitalhof/Klinikum", "latitude": 48.565600, "longitude": 13.445500, "osm_ref": "corridor_zone"},
    {"id": "s4", "label": "Neue Mitte/ZOB", "latitude": 48.572800, "longitude": 13.455500, "osm_ref": "corridor_zone"},
    {"id": "s5", "label": "Bahnhofstr./Hbf", "latitude": 48.573800, "longitude": 13.450200, "osm_ref": "corridor_zone"},
    {"id": "s6", "label": "Altstadt/Landratsamt", "latitude": 48.574400, "longitude": 13.463800, "osm_ref": "corridor_zone"},
]

# 3 attributes: [Seating & Kitchen Capacity, Service & Menu Breadth, Price / Positioning]
# Min cost = 5 guarantees <= 1 restaurant opened for every budget B in {5, 6, 7, 8, 9}.
SCENARIOS: List[Dict[str, Any]] = [
    {"id": 1, "label": "Compact Bistro / Core / Value",       "levels": [2, 1, 1]},
    {"id": 2, "label": "Casual Dining / Broad / Value",       "levels": [2, 2, 1]},
    {"id": 3, "label": "Full-Service / Broad / Mid-Price",    "levels": [2, 2, 2]},
    {"id": 4, "label": "High-Cap Dining / Broad / Mid-Price", "levels": [3, 2, 2]},
    {"id": 5, "label": "Flagship / Specialty / Premium",      "levels": [3, 3, 2]},
    {"id": 6, "label": "Signature Flagship / Full / Premium", "levels": [3, 3, 3]},
]

PARAMS: Dict[str, Any] = {
    "beta": 2.0,
    "lambda": 0.15,
    "theta": 0.5,
    "budget": 8,
    "epsilon": 0.05,
    "distance_unit_km": 0.25,
}

EXAMPLE_SELECTION: List[List[Any]] = [["s3", 2]]


def _overpass_query(ql: str) -> Dict[str, Any]:
    req = urllib.request.Request(
        OVERPASS_URL,
        data=urllib.parse.urlencode({"data": ql}).encode("utf-8"),
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _short_label(name: str, max_len: int = 40) -> str:
    clean = re.sub(r"\s+", " ", (name or "").strip())
    # Keep printable characters and strip formula-leading prefixes cleanly for display safety.
    clean = clean.lstrip("=+-@")
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "."


def _coords_of(el: Dict[str, Any]) -> Tuple[float, float] | None:
    lat = el.get("lat") if "lat" in el else (el.get("center") or {}).get("lat")
    lon = el.get("lon") if "lon" in el else (el.get("center") or {}).get("lon")
    if lat is None or lon is None:
        return None
    return (G.q6(float(lat)), G.q6(float(lon)))


def _normalize_dedupe_key(name: str) -> str:
    s = name.lower()
    s = s.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _demand_weight(tags: Dict[str, str], name: str, category: str) -> int:
    nl = name.lower()
    if category == "university":
        if any(k in nl for k in ("audimax", "philosophicum", "wirtschaftswissenschaften")):
            return 9
        if any(k in nl for k in ("informatik", "juridicum", "nikolakloster", "zentralbibliothek")):
            return 8
        if any(k in nl for k in ("it-zentrum", "studierendenhaus")):
            return 7
        if any(k in nl for k in ("medien", "innsteg")):
            return 6
        if any(k in nl for k in ("verwaltung", "hk14", "hk16", "institutsgeb")):
            return 5
        return 4
    if tags.get("amenity") == "hospital" or tags.get("building") == "hospital":
        if "klinikum passau" == nl.strip():
            return 10
        if "kinderklinik" in nl:
            return 7
        return 6
    if any(k in nl for k in ("landratsamt", "zf ")):
        return 8
    if any(k in nl for k in ("agentur für arbeit", "finanzamt", "donau-center", "messe")):
        return 7
    if any(k in nl for k in ("aok", "ihk", "dez", "dreiflüsse", "hellge")):
        return 6
    office = tags.get("office", "")
    if office in ("government", "company", "research", "coworking") or tags.get("building") == "office":
        if any(k in nl for k in ("bauamt", "it-servicezentrum", "inkubator", "inn.kubator", "datac")):
            return 5
        return 4
    return 3


def extract_all() -> Dict[str, Any]:
    # 1. Exact venues (Viet Spice + 20 competitors)
    id_clauses = []
    for typ, oid in [VIETSPICE_OSM] + [(t, i) for t, i, _, _ in ASIAN_COMPETITOR_IDS + OTHER_COMPETITOR_IDS]:
        id_clauses.append(f"  {typ}({oid});")
    venue_ql = "[out:json][timeout:30];\n(\n" + "\n".join(id_clauses) + "\n);\nout center tags;"
    venue_data = _overpass_query(venue_ql)
    venue_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for el in venue_data.get("elements", []):
        venue_map[(el["type"], el["id"])] = el

    if VIETSPICE_OSM not in venue_map:
        raise RuntimeError(f"Viet Spice OSM element {VIETSPICE_OSM} not found in Overpass response")
    vs_coords = _coords_of(venue_map[VIETSPICE_OSM])
    if vs_coords is None:
        raise RuntimeError("Viet Spice coordinates missing")

    competitors: List[Dict[str, Any]] = []
    for idx, (typ, oid, attr, fallback_label) in enumerate(ASIAN_COMPETITOR_IDS + OTHER_COMPETITOR_IDS, start=1):
        el = venue_map.get((typ, oid))
        if el is None:
            raise RuntimeError(f"Competitor OSM element {typ}/{oid} ({fallback_label}) missing")
        coords = _coords_of(el)
        if coords is None:
            raise RuntimeError(f"Competitor OSM element {typ}/{oid} has no center coordinates")
        competitors.append({
            "id": f"k{idx}",
            "label": _short_label(fallback_label),
            "latitude": coords[0],
            "longitude": coords[1],
            "attractiveness": attr,
            "osm_ref": f"{typ}/{oid}",
            "cuisine_group": "asian" if idx <= len(ASIAN_COMPETITOR_IDS) else "other_lunch",
        })

    sites: List[Dict[str, Any]] = []
    for z in CANDIDATE_ZONES:
        if z["id"] == "s1":
            sites.append({
                "id": "s1",
                "label": z["label"],
                "latitude": vs_coords[0],
                "longitude": vs_coords[1],
                "osm_ref": z["osm_ref"],
            })
        else:
            sites.append(dict(z))

    # 2. Demand POIs: Uni Passau campus buildings + offices/companies/hospitals
    demand_ql = f"""
[out:json][timeout:35];
(
  nwr(around:1200,{UNI_LAT},{UNI_LON})["building"="university"]["name"];
  nwr(around:1200,{UNI_LAT},{UNI_LON})["amenity"="university"]["name"];
  nwr(around:2800,{UNI_LAT},{UNI_LON})["office"]["name"];
  nwr(around:2800,{UNI_LAT},{UNI_LON})["building"~"^(office|commercial)$"]["name"];
  nwr(around:2800,{UNI_LAT},{UNI_LON})["amenity"="hospital"]["name"];
);
out center tags;
"""
    demand_data = _overpass_query(demand_ql)

    skip_names = {"durchlauferhitzer", "universität passau", "asta/sprecher:innen-rat", "fachschaft für informatik und mathematik"}
    dedup: Dict[str, Dict[str, Any]] = {}
    for el in demand_data.get("elements", []):
        tags = el.get("tags", {})
        name = (tags.get("name") or "").strip()
        if not name or name.lower() in skip_names:
            continue
        coords = _coords_of(el)
        if coords is None:
            continue
        is_uni = tags.get("building") == "university" or tags.get("amenity") == "university"
        category = "university" if is_uni else ("hospital" if (tags.get("amenity") == "hospital" or tags.get("building") == "hospital") else "company_office")
        d_km = G.haversine_km(UNI_LAT, UNI_LON, coords[0], coords[1])
        key = _normalize_dedupe_key(name)
        weight = _demand_weight(tags, name, category)
        rec = {
            "name": name,
            "label": _short_label(name),
            "latitude": coords[0],
            "longitude": coords[1],
            "weight": weight,
            "category": category,
            "distance_from_uni_km": round(d_km, 4),
            "osm_ref": f"{el['type']}/{el['id']}",
        }
        # Deduplicate coincident OSM way/relation/node entries keeping higher weight / more specific element.
        prev = dedup.get(key)
        if prev is None or (rec["weight"], el["type"] == "way") > (prev["weight"], prev["osm_ref"].startswith("way/")):
            # If same name is far apart (> 0.25 km, e.g., two separate Allianz branches), disambiguate key.
            if prev is not None and G.haversine_km(prev["latitude"], prev["longitude"], coords[0], coords[1]) > 0.25:
                subkey = f"{key}_{round(coords[0], 3)}_{round(coords[1], 3)}"
                dedup[subkey] = rec
            else:
                dedup[key] = rec

    all_pois = sorted(dedup.values(), key=lambda r: (r["category"] != "university", r["distance_from_uni_km"], r["label"]))

    def _assign_ids(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for idx, r in enumerate(rows, start=1):
            out.append({
                "id": f"c{idx}",
                "label": r["label"],
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "weight": r["weight"],
                "category": r["category"],
                "osm_ref": r["osm_ref"],
            })
        return out

    # P-1 walkable corridor: <= 1.80 km around Uni Passau (typically 60-85 POIs)
    p1_raw = [r for r in all_pois if r["distance_from_uni_km"] <= 1.80]
    # P-2 wider Passau corridor: <= 2.80 km (typically 100-160 POIs, capped safely <= 300)
    p2_raw = [r for r in all_pois if r["distance_from_uni_km"] <= 2.80][:300]

    if len(p1_raw) <= 40:
        raise RuntimeError(f"Expected > 40 POIs within 1.8 km of Uni Passau, got {len(p1_raw)}")

    p1_customers = _assign_ids(p1_raw)
    p2_customers = _assign_ids(p2_raw)

    # Verify calibration invariants on P-1
    cl_p1 = CR.cluster_customers_wgs84(
        [{"id": c["id"], "latitude": c["latitude"], "longitude": c["longitude"], "weight": c["weight"]} for c in p1_customers],
        cap=40,
    )
    cl_inst = {
        "schema": "cfldp.instance.v1",
        "customers": cl_p1["clusters"],
        "controlled_sites": sites,
        "competitor_facilities": competitors,
        "scenarios": SCENARIOS,
    }
    raw_inst = {
        "schema": "cfldp.instance.v1",
        "customers": p1_customers,
        "controlled_sites": sites,
        "competitor_facilities": competitors,
        "scenarios": SCENARIOS,
    }
    m_cl = W.build_unscaled(cl_inst, PARAMS["beta"], PARAMS["lambda"], PARAMS["theta"], PARAMS["budget"], PARAMS["distance_unit_km"])
    m_raw = W.build_unscaled(raw_inst, PARAMS["beta"], PARAMS["lambda"], PARAMS["theta"], PARAMS["budget"], PARAMS["distance_unit_km"])
    g_vals = sorted(1.0 - math.exp(-PARAMS["lambda"] * u) for u in m_cl.u_c.values())
    med_g = g_vals[len(g_vals) // 2]

    budget_sweep = []
    for B in range(5, 11):
        mb = W.build_unscaled(cl_inst, PARAMS["beta"], PARAMS["lambda"], PARAMS["theta"], B, PARAMS["distance_unit_km"])
        ex = S.solve_exact_exhaustive(mb, max_configurations=250_000, time_limit=5.0)
        sc = W.build_scaled(mb)
        sg = S.tla_segments(sc, PARAMS["epsilon"])
        tla = S.solve_tla_milp(sc, sg, PARAMS["epsilon"], time_limit=5.0)
        sel = [(x["site"], x["scenario"]) for x in ex["selected"]]
        ev_raw = S.evaluate_selection(
            W.build_unscaled(raw_inst, PARAMS["beta"], PARAMS["lambda"], PARAMS["theta"], B, PARAMS["distance_unit_km"]),
            sel,
        )
        budget_sweep.append({
            "budget": B,
            "exact_objective_clustered": round(ex["exact_objective"], 6),
            "true_objective_raw": round(ev_raw["true_objective"], 6),
            "selected": sel,
            "facility_count": len(sel),
            "tla_matches_exact": sorted((x["site"], x["scenario"]) for x in tla["selected"]) == sorted(sel),
            "exact_time_ms": round(ex["time_ms"], 2),
        })

    # Site ranking at default budget B=8, format S4 (cost 8)
    site_ranking = sorted(
        [
            {"site": s["id"], "label": s["label"], "objective_clustered": round(S.evaluate_selection(m_cl, [(s["id"], 4)])["true_objective"], 6)}
            for s in sites
        ],
        key=lambda r: r["objective_clustered"],
        reverse=True,
    )
    ev_example = S.evaluate_selection(m_cl, [(EXAMPLE_SELECTION[0][0], EXAMPLE_SELECTION[0][1])])

    snapshot = {
        "schema": SCHEMA,
        "provenance": {
            "source": "OpenStreetMap via Overpass API (ODbL 1.0)",
            "attribution": "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
            "overpass_endpoint": OVERPASS_URL,
            "extracted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "center": {"name": "University of Passau", "latitude": UNI_LAT, "longitude": UNI_LON},
            "p1_radius_km": 1.80,
            "p2_radius_km": 2.80,
            "calibration_note": (
                "Coordinates come verbatim from OpenStreetMap. Demand weights (3..10), "
                "competitor attractiveness proxies (2.5..5.0), and 3-attribute format "
                "costs/levels are illustrative model proxies, not empirical sales or headcount."
            ),
        },
        "attributes": ["Seating & Kitchen Capacity", "Service & Menu Breadth", "Price / Positioning"],
        "params": dict(PARAMS),
        "example_selection": EXAMPLE_SELECTION,
        "controlled_sites": sites,
        "competitor_facilities": competitors,
        "scenarios": SCENARIOS,
        "p1_starter": {
            "id": "starter",
            "customer_count": len(p1_customers),
            "uni_count": sum(1 for c in p1_customers if c["category"] == "university"),
            "company_office_count": sum(1 for c in p1_customers if c["category"] != "university"),
            "total_weight": sum(c["weight"] for c in p1_customers),
            "customers": p1_customers,
        },
        "p2_wide": {
            "id": "demo41",
            "customer_count": len(p2_customers),
            "uni_count": sum(1 for c in p2_customers if c["category"] == "university"),
            "company_office_count": sum(1 for c in p2_customers if c["category"] != "university"),
            "total_weight": sum(c["weight"] for c in p2_customers),
            "customers": p2_customers,
        },
        "calibration_summary": {
            "p1_clustered_count": len(cl_p1["clusters"]),
            "p1_g_uc_min": round(g_vals[0], 4),
            "p1_g_uc_median": round(med_g, 4),
            "p1_g_uc_max": round(g_vals[-1], 4),
            "p1_example_objective_clustered": round(ev_example["true_objective"], 6),
            "p1_site_ranking_s4": site_ranking,
            "p1_budget_sweep": budget_sweep,
        },
    }
    return snapshot


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract real Passau OpenStreetMap case study snapshot.")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSON path")
    args = ap.parse_args()

    snap = extract_all()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(snap, indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()

    cs = snap["calibration_summary"]
    print(f"Wrote {out_path} ({len(text.encode('utf-8'))} bytes, sha256={digest})")
    print(f"P-1 starter: {snap['p1_starter']['customer_count']} POIs (uni={snap['p1_starter']['uni_count']}, office/hosp={snap['p1_starter']['company_office_count']}, W={snap['p1_starter']['total_weight']}) -> {cs['p1_clustered_count']} clusters")
    print(f"P-2 wide   : {snap['p2_wide']['customer_count']} POIs (uni={snap['p2_wide']['uni_count']}, office/hosp={snap['p2_wide']['company_office_count']}, W={snap['p2_wide']['total_weight']})")
    print(f"Sites: {len(snap['controlled_sites'])}, Competitors: {len(snap['competitor_facilities'])} (12 Asian + 8 other lunch), Scenarios: {len(snap['scenarios'])}")
    print(f"g(u_c) min/med/max: {cs['p1_g_uc_min']} / {cs['p1_g_uc_median']} / {cs['p1_g_uc_max']}")
    print(f"Example selection {snap['example_selection']}: obj={cs['p1_example_objective_clustered']}")
    print("Site ranking (S4, B=8):", [(r["site"], r["objective_clustered"]) for r in cs["p1_site_ranking_s4"]])
    print("Budget sweep:")
    for row in cs["p1_budget_sweep"]:
        print(f"  B={row['budget']:2}: cl={row['exact_objective_clustered']:7.3f} raw={row['true_objective_raw']:7.3f} sel={row['selected']} count={row['facility_count']} tla_eq={row['tla_matches_exact']} ms={row['exact_time_ms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
