#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Claims, privacy, and hygiene audit for the CFLDP research companion (v3.0.0).

Standard library only, offline. Audits the public text targets:
    README.md, GLOSSARY.md, LICENSE, prototype/data/LICENSE-DATA.md

Optional ``--pdf PATH`` verifies a compiled technical PDF using ``pdftotext``
(when available) and raw FlateDecode stream inspection plus PDF metadata/XMP
checks (requiring ``Author`` = ``Kieu Minh Tri — University of Passau`` and no
``/Creator``, ``/Producer``, or XMP stream).

Exit codes: 0 clean, 1 violations, 2 usage / missing target.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zlib
from pathlib import Path

SCHEMA = "cfldp.claims_audit.v3"
TOOL_VERSION = "3.0.0"

DEFAULT_TARGETS = (
    "README.md",
    "GLOSSARY.md",
    "LICENSE",
    "prototype/data/LICENSE-DATA.md",
)

ALLOWLISTED_COMPANION_URL = "https://cfldp.kmtri.com/"
EXPECTED_PDF_AUTHOR = "Kieu Minh Tri — University of Passau"

# ---------------------------------------------------------------------------
# Canonical 0-100 values (allowlist)
# ---------------------------------------------------------------------------
EXACT_OPTIMUM_DISPLAY = 29.0247
EXACT_OPTIMUM_LONG = 29.024730973595
EXACT_OPTIMUM_TOL = 5e-5
CONFIGURATIONS = 56_428
TLA_RATIO_65 = 1.2326
TLA_RATIO_TOL = 5e-5
TLA_LIMIT_65 = 1.05
TLA_LIMIT_TOL = 1e-9
LEGACY_ADDITIVE_ERROR = -4.517
LEGACY_TOL = 0.0006
PWL_RATIO_SELECTED = 1.1091
PWL_RATIO_TOL = 5e-5
SEGMENTS_N80 = 579

CANONICAL_NUMBERS = {
    "exact_optimum_display": EXACT_OPTIMUM_DISPLAY,
    "exact_optimum_long": EXACT_OPTIMUM_LONG,
    "exact_optimum_tolerance": EXACT_OPTIMUM_TOL,
    "configurations": CONFIGURATIONS,
    "tla_ratio_customer65": TLA_RATIO_65,
    "tla_eps_limit": TLA_LIMIT_65,
    "legacy_additive_relative_error_pct": LEGACY_ADDITIVE_ERROR,
    "pwl_ratio_selected": PWL_RATIO_SELECTED,
    "tla_segments_n80_eps5": SEGMENTS_N80,
}

# ---------------------------------------------------------------------------
# Required README tokens
# ---------------------------------------------------------------------------
README_REQUIRED_TOKENS = (
    ("R-companion-url", ALLOWLISTED_COMPANION_URL),
    ("R-tech-pdf", "docs/CFLDP_Technical_Document.pdf"),
    ("R-canonical-exact", "29.0247"),
    ("R-canonical-configs", "56,428"),
    ("R-canonical-ratio", "1.2326"),
    ("R-author", "Kieu Minh Tri"),
    ("R-affiliation", "University of Passau"),
    ("R-odbl", "ODbL 1.0"),
)

# ---------------------------------------------------------------------------
# Forbidden patterns (generic; no literal personal PII or model brand names)
# ---------------------------------------------------------------------------
FORBIDDEN = (
    ("F-certified-exact-optimum",
     r"\bcertified\s+exact\s+optimum\b|\bcertified\s+optimal\b|\bproven\s+optimal\b",
     "use 'verified by complete enumeration' for small/canonical exact runs"),
    ("F-gurobi-default",
     r"\bdefault\s+runtime\s+is\s+Gurobi\b|\bpowered\s+by\s+Gurobi\b|\blive\s+Gurobi\b",
     "live solves use open-source SciPy/HiGHS, not Gurobi"),
    ("F-placeholder",
     r"\bTODO\b|\bTBD\b|INSERT_EXACT_LIVE_WEBSITE_URL|<owner>|<your-email>|example\.com",
     "unfinished placeholder token in public document"),
    ("F-unverified-host",
     r"https?://[^\s)\]]*(?:hf\.space|vercel\.app|netlify\.app|onrender\.com|github\.io)",
     "unverified external hosting URL (only https://cfldp.kmtri.com/ is allowlisted)"),
    ("F-personal-github-url",
     r"https?://(?:www\.)?(?:linkedin\.com|twitter\.com|x\.com|orcid\.org|scholar\.google|researchgate)",
     "personal social or profile link is not allowlisted"),
    ("F-ai-trace",
     r"\b(?:ai|llm)[ -]?(?:assist|generat|review|extract|screen|disclos|role[- ]?play)"
     r"|\bsingle\s+ai\s+(?:reviewer|extractor)\b"
     r"|\blarge\s+language\s+models?\b"
     r"|\bLLM\b|\bagentic\b|\bsubagent\b|\bteamwork\b|\bsuperpowers\b|\.team/",
     "AI or internal agent-workflow reference detected"),
    ("F-pii-leak",
     r"(?<!\w)[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com|example\.(?:com|org|net))[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
     r"|(?:\+49|0049)[\s\-]?\d[\d\s\-]{5,}\d"
     r"|[A-Za-z]:\\Users\\[^\\\s\"'`]+|/Users/[^/\s\"'`]+|/home/[^/\s\"'`]+",
     "email address, phone number, or local OS user path detected"),
    ("F-old-pdf-path",
     r"cfldp_2026_mapping_review",
     "superseded standalone PDF path referenced"),
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ").replace("**", "").replace("`", "")).strip()


def _float(tok: str) -> float:
    return float(tok.replace("−", "-").replace("+", "").replace(",", ""))


def _chk_exact_optimum(m: re.Match) -> str | None:
    v = _float(m.group(1))
    if abs(v - EXACT_OPTIMUM_DISPLAY) <= EXACT_OPTIMUM_TOL or abs(v - EXACT_OPTIMUM_LONG) <= EXACT_OPTIMUM_TOL:
        return None
    return f"exact optimum {m.group(1)} outside tolerance {EXACT_OPTIMUM_TOL} of {EXACT_OPTIMUM_DISPLAY}"


def _chk_configurations(m: re.Match) -> str | None:
    n = int(m.group(1).replace(",", ""))
    return None if n == CONFIGURATIONS else f"configuration count {n} != {CONFIGURATIONS}"


def _chk_ratio_limit(m: re.Match) -> str | None:
    a, b = _float(m.group(1)), _float(m.group(2))
    if abs(a - TLA_RATIO_65) <= TLA_RATIO_TOL and abs(b - TLA_LIMIT_65) <= TLA_LIMIT_TOL:
        return None
    return f"TLA ratio/limit {m.group(1)}/{m.group(2)} != {TLA_RATIO_65}/{TLA_LIMIT_65}"


def _chk_legacy_error(m: re.Match) -> str | None:
    v = _float(m.group(1))
    if abs(v - LEGACY_ADDITIVE_ERROR) <= LEGACY_TOL:
        return None
    return f"legacy additive relative error {m.group(1)}% != {LEGACY_ADDITIVE_ERROR}%"


def _chk_pwl_selected(m: re.Match) -> str | None:
    v = _float(m.group(1))
    if abs(v - PWL_RATIO_SELECTED) <= PWL_RATIO_TOL:
        return None
    return f"PWL / omega ratio {m.group(1)} != {PWL_RATIO_SELECTED}"


def _chk_segments_n80(m: re.Match) -> str | None:
    n = int(m.group(1).replace(",", ""))
    return None if n == SEGMENTS_N80 else f"TLA segment count {n} != {SEGMENTS_N80}"


NUMERIC_CHECKS = (
    ("N-exact-optimum", re.compile(r"exact\s+optimum[^0-9]{0,20}(\d+\.\d+)", re.I), _chk_exact_optimum),
    ("N-configurations", re.compile(r"\ball\s+([0-9][0-9,]{2,})\s+budget[- ]feasible\s+configurations\b", re.I), _chk_configurations),
    ("N-tla-ratio-limit", re.compile(r"\bratio\s+(\d+\.\d+)\s+(?:vs\.?|versus)\s+(?:limit\s+)?(\d+\.\d+)", re.I), _chk_ratio_limit),
    ("N-legacy-additive-error", re.compile(r"legacy\s+additive\s+relative\s+error[^−\-\d]{0,25}([−\-+]?\d+\.\d+)\s*%", re.I), _chk_legacy_error),
    ("N-pwl-ratio-selected", re.compile(r"PWL\s*/\s*(?:ω|omega)\s+ratio\s*=\s*(\d+\.\d+)", re.I), _chk_pwl_selected),
    ("N-tla-segments", re.compile(r"TLA\s+segments\s*\(N=80,\s*(?:ε|eps)=5%\)\s*[|:]\s*(\d+)", re.I), _chk_segments_n80),
)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def audit_text(text: str, filename: str = "<string>") -> list[dict]:
    violations: list[dict] = []
    for rule_id, pattern, detail in FORBIDDEN:
        for m in re.finditer(pattern, text, flags=re.I):
            violations.append({
                "file": filename,
                "rule": rule_id,
                "kind": "forbidden",
                "line": _line_of(text, m.start()),
                "match": m.group(0)[:80],
                "detail": detail,
            })
    for rule_id, regex, check in NUMERIC_CHECKS:
        for m in regex.finditer(text):
            err = check(m)
            if err:
                violations.append({
                    "file": filename,
                    "rule": rule_id,
                    "kind": "numeric",
                    "line": _line_of(text, m.start()),
                    "match": m.group(0)[:80],
                    "detail": err,
                })
    if filename == "README.md":
        norm = _norm(text)
        for rule_id, token in README_REQUIRED_TOKENS:
            if token not in norm:
                violations.append({
                    "file": filename,
                    "rule": rule_id,
                    "kind": "required",
                    "line": 1,
                    "match": token,
                    "detail": f"missing required README content: {token!r}",
                })
    return violations


def audit_pdf(pdf_path: Path, filename: str) -> list[dict]:
    violations: list[dict] = []
    raw = pdf_path.read_bytes()
    if b"<x:xmpmeta" in raw:
        violations.append({"file": filename, "rule": "P-pdf-xmp", "kind": "pdf", "line": 0, "match": "<x:xmpmeta", "detail": "XMP metadata stream must be stripped"})
    for key in (b"/Creator", b"/Producer", b"/CreationDate", b"/ModDate"):
        if re.search(key + rb"\s*[<(]", raw):
            violations.append({"file": filename, "rule": f"P-pdf-{key[1:].decode().lower()}", "kind": "pdf", "line": 0, "match": key.decode(), "detail": f"PDF Info key {key.decode()} must be stripped"})
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        meta = dict(reader.metadata or {})
        author = str(meta.get("/Author", ""))
        if author != EXPECTED_PDF_AUTHOR:
            violations.append({"file": filename, "rule": "P-pdf-author", "kind": "pdf", "line": 0, "match": author, "detail": f"expected PDF /Author={EXPECTED_PDF_AUTHOR!r}"})
        if "CFLDP_Technical_Document" in filename and not reader.outline:
            violations.append({"file": filename, "rule": "P-pdf-outline", "kind": "pdf", "line": 0, "match": "0", "detail": "PDF should include navigation bookmarks"})
    except ImportError:
        pass
    # Scan decompressed FlateDecode streams
    stream_pat = re.compile(
        rb"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com|example\.(?:com|org|net))[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        rb"|(?<![0-9A-Za-z.])(?:\+49|0049)[\s\-]?\d[\d\s\-]{5,}\d"
        rb"|[A-Za-z]:\\Users\\[^\\\s\"'`]+|/Users/[^/\s\"'`]+|/home/[^/\s\"'`]+"
        rb"|\b(?:ai|llm)[ -]?(?:assist|generat|review|extract|screen|disclos)"
        rb"|\bsuperpowers\b|\.team/|\bsubagent\b|\bteamwork\b|\bagentic\b",
        re.I,
    )
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        blob = m.group(1)
        try:
            data = zlib.decompress(blob)
        except Exception:
            data = blob
        for hm in stream_pat.finditer(data):
            tok = hm.group(0)
            if tok.startswith(b"0049") and tok.isdigit():
                continue  # CID font glyph-ID hex stream, not a phone number
            violations.append({"file": filename, "rule": "P-pdf-stream", "kind": "pdf", "line": 0, "match": tok.decode("latin1", "replace")[:80], "detail": "forbidden pattern in PDF stream"})
    # Scan extracted text via pdftotext when installed
    try:
        proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, check=True)
        txt = proc.stdout.decode("utf-8", errors="replace")
        for v in audit_text(txt, filename=filename):
            if v["kind"] == "forbidden":
                violations.append(v)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    return violations


def audit_repo(repo_root: Path, targets: tuple[str, ...] = DEFAULT_TARGETS, pdf: str | None = None) -> dict:
    checked = []
    missing = []
    violations: list[dict] = []
    for rel in targets:
        p = repo_root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        text = p.read_text(encoding="utf-8")
        vs = audit_text(text, filename=rel)
        violations.extend(vs)
        checked.append({"file": rel, "bytes": len(text.encode("utf-8")), "lines": len(text.splitlines()), "violations": len(vs)})
    if pdf:
        p_pdf = repo_root / pdf
        if not p_pdf.is_file():
            missing.append(pdf)
        else:
            vs = audit_pdf(p_pdf, filename=pdf)
            violations.extend(vs)
            checked.append({"file": pdf, "bytes": p_pdf.stat().st_size, "lines": 0, "violations": len(vs)})
    return {
        "schema": SCHEMA,
        "tool_version": TOOL_VERSION,
        "ok": (not missing and not violations),
        "checked": checked,
        "missing": missing,
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit public CFLDP research companion files for claims, PII, and hygiene.")
    ap.add_argument("targets", nargs="*", help="relative paths to audit (default: README.md, GLOSSARY.md, LICENSE, prototype/data/LICENSE-DATA.md)")
    ap.add_argument("--repo-root", default=None, help="repository root directory")
    ap.add_argument("--pdf", default=None, help="optional PDF path (relative to repo root) to audit")
    ap.add_argument("--expected-tests", type=int, default=None, help="recorded passing Python test count (logged in JSON output)")
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    args = ap.parse_args(argv)

    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[2]
    targets = tuple(args.targets) if args.targets else DEFAULT_TARGETS
    report = audit_repo(root, targets, pdf=args.pdf)
    if args.expected_tests is not None:
        report["expected_tests"] = args.expected_tests

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status = "CLEAN" if report["ok"] else "VIOLATIONS"
        print(f"claims_audit {TOOL_VERSION} — {status} ({len(report['violations'])} violation(s), {len(report['checked'])} file(s), {len(report['missing'])} missing)")
        for item in report["checked"]:
            print(f"  checked {item['file']}  bytes={item['bytes']}  lines={item['lines']}  violations={item['violations']}")
        for m in report["missing"]:
            print(f"  [missing] {m}")
        for v in report["violations"]:
            print(f"  [{v['kind']}] {v['rule']} {v['file']}:{v['line']} :: {v['match']!r} — {v['detail']}")

    if report["missing"]:
        return 2
    return 0 if not report["violations"] else 1


if __name__ == "__main__":
    sys.exit(main())
