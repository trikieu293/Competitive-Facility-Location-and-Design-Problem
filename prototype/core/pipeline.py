"""CFLDP pipeline foundation: frozen-original guard + core benchmark suite.

This module is the first, foundational part of the ``cfldp.pipeline``
deliverable described in the 261224 plan.  It intentionally contains only:

* **Freeze guard** - ``PROTECTED_PATHS`` (the eight frozen 2024
  originals), ``ProtectedPathError`` and ``guard_output_path(path)``, plus
  SHA-256 helpers and ``assert_protected_unchanged()``.
* **Core benchmark suite** - the deterministic registry
  ``cfldp-bench-core@1.0.0`` (schema ``cfldp.benchmark_suite.v1``), the four
  bundled canonical instance hashes, golden parity anchors, a small suite
  runner and the ``python -m core.pipeline`` CLI for deterministic parity verification.
* A reproducible ``build_canonical_instances(out_dir)`` helper (the "build"
  exercised by the freeze test; writes only to an explicit output directory).

Nothing here writes to the repository by itself and no writer opens a
protected path: every write goes through :func:`guard_output_path`.

Guard rule (documented interpretation of the plan wording "equals or lies
under a protected path or the original research root"):

1. a candidate path equal to, or lying under, any of the eight protected
   files is rejected;
2. a candidate equal to the original research root (the repository root that
   holds the frozen originals) is rejected;
3. any other candidate *under* that root is rejected unless it lies inside an
   explicitly permitted output root (``prototype/data``, ``benchmarks``,
   ``artifacts``).  Paths outside the repository (for example the task run
   directory) are allowed.

This keeps the "no write path can reach the frozen originals / the research
root" invariant by construction while still allowing the explicit output
directories named by the plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

__all__ = [
    "PROJECT_ROOT", "RESEARCH_ROOT", "PROTECTED_PATHS", "OPTIONAL_PROTECTED_PATHS", "PROTECTED_SHA256",
    "WRITABLE_OUTPUT_ROOTS", "ProtectedPathError", "ProtectedHashError",
    "SuiteValidationError", "guard_output_path", "sha256_file",
    "protected_paths", "protected_hashes", "assert_protected_unchanged",
    "CANONICAL_INSTANCE_FILES", "BUNDLED_INSTANCE_SHA256",
    "canonical_instance_hashes", "assert_canonical_instances_unchanged",
    "build_canonical_instances", "SUITE_SCHEMA", "SUITE_ID", "SUITE_VERSION",
    "SUITE_REF", "GENERATOR_VERSION", "SUITE_CASES", "canonical_json",
    "canonical_json_sha256", "suite_sha256", "core_suite", "validate_suite",
    "load_suite", "write_suite_json", "GOLDEN_SUITE_ANCHORS",
    "GOLDEN_INSTANCE_SHA256", "run_core_suite", "parity_view",
    "compare_parity", "main",
    # Manifest, --check class split, benchmark records, cap isolation
    "MANIFEST_SCHEMA", "BENCHMARK_RESULT_SCHEMA", "BUNDLE_CHECK_SCHEMA",
    "ARTIFACT_CLASS_DETERMINISTIC", "ARTIFACT_CLASS_OBSERVATION",
    "ARTIFACT_CLASSES", "MANIFEST_FILENAME", "CORE_BUNDLE_ID",
    "PUBLIC_EXACT_CAP_DEFAULT", "PUBLIC_EXACT_CAP_HARD",
    "BENCHMARK_ONLY_EXACT_CAP", "VOLATILE_TIMESTAMP_KEYS",
    "ManifestError", "BenchmarkRecordError", "CapIsolationError",
    "BenchmarkLimits", "resolve_public_exact_cap", "mask_volatile_timestamps",
    "bytes_equal_ignoring_volatile_timestamps", "first_differing_byte",
    "BENCHMARK_RECORD_REQUIRED_FIELDS", "benchmark_record_content",
    "benchmark_record_sha256", "make_benchmark_record",
    "validate_benchmark_record", "benchmark_records_from_suite_result",
    "build_bundle_manifest", "validate_manifest", "write_bundle_manifest",
    "load_bundle_manifest", "regenerate_artifact", "regenerate_to_bytes",
    "emit_core_bundle", "verify_bundle",
]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# prototype/core/pipeline.py -> prototype/core -> prototype -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: The original research root (holds the eight frozen 2024 originals).
RESEARCH_ROOT = PROJECT_ROOT

#: The eight frozen 2024 originals, relative to the repository root (plan
#: section 5.4 / module_contracts 5.4, in plan order).
PROTECTED_PATHS = (
    "main.py",
    "TLA.py",
    "exact.py",
    "temp_model_for_fixing.py",
    "CFLDP (old).py",
    "result_9.csv",
    "result_15.csv",
    "Results.xlsx",
)

#: Untracked local research workbook: verified when present, skipped cleanly
#: on fresh clones / CI where it is excluded via .gitignore.
OPTIONAL_PROTECTED_PATHS = frozenset({"Results.xlsx"})

#: Recorded baseline SHA-256 of the eight originals.
PROTECTED_SHA256: Dict[str, str] = {
    "main.py": "06cee892882c7b35f53465946d38dedf3165d38a504ee52069d46560ae00b62d",
    "TLA.py": "256a921a18370f9c5452a96becb36a97d5ae1db5c7c341de3b68d05f895ec496",
    "exact.py": "3e1b89230da6b43d0eeae28d665db3e585b62320843508acb94bd4089d621f78",
    "temp_model_for_fixing.py": "2966fbea5b88eed3e99228fcf985d5d86e99c7e2e712f28baa5b52b4b65c943a",
    "CFLDP (old).py": "8e9ccbbae5295884d34863eefec63515cd209b8857177554f973ab9aa1686d6b",
    "result_9.csv": "dad225ed1f9c6330bda1f9764d93b2cae216f399cf49905504891c816483dcbe",
    "result_15.csv": "45594aff3a83aa046e2c6040f7407aa680c57b22eba0eeae9bfeb91bcd648a10",
    "Results.xlsx": "8a77fd59500371fbed801bd1fd7030bd521d4cca470133544b50dea4933d098a",
}

#: Explicit output roots permitted under the repository root (relative).
WRITABLE_OUTPUT_ROOTS = ("prototype/data", "benchmarks", "artifacts")


class ProtectedPathError(PermissionError):
    """Raised by :func:`guard_output_path` before any write to a forbidden path."""

    def __init__(self, path: Any, reason: str = "") -> None:
        self.path = str(path)
        message = f"refusing to write to protected path: {self.path}"
        if reason:
            message = f"{message} ({reason})"
        super().__init__(message)


class ProtectedHashError(RuntimeError):
    """Raised when a frozen original's SHA-256 differs from the baseline."""


class SuiteValidationError(ValueError):
    """Raised when a benchmark suite payload violates cfldp.benchmark_suite.v1."""


def _resolved(path: Any) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    return p.resolve(strict=False)


def protected_paths(root: Optional[Any] = None) -> tuple:
    """Return the eight protected files as absolute paths under ``root``."""
    base = Path(root) if root is not None else PROJECT_ROOT
    return tuple(base / name for name in PROTECTED_PATHS)


def guard_output_path(path: Any) -> Path:
    """Validate a candidate output path; return its resolved form.

    Raises :class:`ProtectedPathError` if the path equals or lies under one of
    the eight frozen originals, equals the original research root, or lies
    under that root outside an explicitly permitted output root.
    """
    rp = _resolved(path)

    # 1. The eight frozen originals (equal to, or under, a protected file).
    for name in PROTECTED_PATHS:
        pp = _resolved(PROJECT_ROOT / name)
        if rp == pp or pp in rp.parents:
            raise ProtectedPathError(rp, f"frozen original {name!r}")

    # 2. The original research root itself.
    root = _resolved(RESEARCH_ROOT)
    if rp == root:
        raise ProtectedPathError(rp, "original research root")

    # 3. Anything else under the research root, except explicit output roots.
    if root in rp.parents:
        allowed = tuple(_resolved(PROJECT_ROOT / rel) for rel in WRITABLE_OUTPUT_ROOTS)
        if not any(rp == a or a in rp.parents for a in allowed):
            raise ProtectedPathError(
                rp, "outside the explicit output roots " + ", ".join(WRITABLE_OUTPUT_ROOTS))

    return rp


def sha256_file(path: Any) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_hashes(root: Optional[Any] = None) -> Dict[str, str]:
    """Current SHA-256 values of the frozen originals present under ``root``.

    Files in :data:`OPTIONAL_PROTECTED_PATHS` (``Results.xlsx``) are included
    when present on disk and omitted cleanly when absent (e.g. fresh clones).
    """
    base = Path(root) if root is not None else PROJECT_ROOT
    out: Dict[str, str] = {}
    for name in PROTECTED_PATHS:
        p = base / name
        if name in OPTIONAL_PROTECTED_PATHS and not p.is_file():
            continue
        out[name] = sha256_file(p)
    return out


def assert_protected_unchanged(expected: Optional[Mapping[str, str]] = None,
                               root: Optional[Any] = None) -> Dict[str, str]:
    """Verify required frozen originals exist and all present originals match baseline."""
    base = Path(root) if root is not None else PROJECT_ROOT
    missing = [name for name in PROTECTED_PATHS
               if name not in OPTIONAL_PROTECTED_PATHS and not (base / name).is_file()]
    if missing:
        raise ProtectedHashError("missing required frozen original(s): " + ", ".join(missing))
    want = dict(PROTECTED_SHA256 if expected is None else expected)
    got = protected_hashes(base)
    bad = [name for name, digest in got.items() if digest != want.get(name)]
    if bad:
        detail = ", ".join(f"{n}: {got.get(n)} != {want.get(n)}" for n in bad)
        raise ProtectedHashError("frozen original SHA-256 mismatch: " + detail)
    return got


# ---------------------------------------------------------------------------
# Bundled canonical instances (4 files under prototype/data/instances)
# ---------------------------------------------------------------------------
#: (file name, n_customer, seed, expected file SHA-256)
CANONICAL_INSTANCE_FILES = (
    ("cfldp_n80_s100.json", 80, 100,
     "79b64da1b0f1bbc40e98a49039d222243001810ea8e88bba73bb214b4bf54cf9"),
    ("cfldp_n30_s100.json", 30, 100,
     "744533b7d7ac46ad52582e38588670b4e649a59c0949a887baa5836952e2d985"),
    ("cfldp_n30_s101.json", 30, 101,
     "049823d3e6610d1d4d6a56d5dc08d0d86da55804afafd0bced6f2d16b54bf2d0"),
    ("cfldp_n120_s100.json", 120, 100,
     "310b396f89eec82b23b77f2d517b7e9f442a85fe40844278b9e613366428a2a3"),
)

BUNDLED_INSTANCE_SHA256: Dict[str, str] = {
    name: digest for (name, _n, _seed, digest) in CANONICAL_INSTANCE_FILES
}

#: Generator tag recorded in every instance provenance.
INSTANCE_PROVENANCE_EXPORTED_BY = "prototype/tools/build_data.py"


def _default_instances_dir() -> Path:
    return PROJECT_ROOT / "prototype" / "data" / "instances"


def canonical_instance_hashes(instances_dir: Optional[Any] = None) -> Dict[str, str]:
    """File SHA-256 of the four bundled canonical instance files."""
    base = Path(instances_dir) if instances_dir is not None else _default_instances_dir()
    return {name: sha256_file(base / name) for (name, _n, _seed, _d) in CANONICAL_INSTANCE_FILES}


def assert_canonical_instances_unchanged(instances_dir: Optional[Any] = None) -> Dict[str, str]:
    """Verify the four bundled instance files against the recorded hashes."""
    got = canonical_instance_hashes(instances_dir)
    bad = [name for name in BUNDLED_INSTANCE_SHA256
           if got.get(name) != BUNDLED_INSTANCE_SHA256[name]]
    if bad:
        raise ProtectedHashError("bundled canonical instance hash mismatch: " + ", ".join(bad))
    return got


def build_canonical_instances(out_dir: Any, core: Optional[Any] = None) -> Dict[str, str]:
    """Rebuild the four canonical instances into ``out_dir`` (guarded writes).

    Mirrors ``prototype/tools/build_data.py::build_canonical_instances``:
    ``generate_instance(n, seed)`` + ``provenance.exported_by`` + ``json.dump(indent=1)``.
    Returns ``{file name: sha256}`` of the written files.  Writes only through
    :func:`guard_output_path`, so it cannot touch the frozen originals.
    """
    c = _core(core)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    for (name, n, seed, _digest) in CANONICAL_INSTANCE_FILES:
        inst = c.generate_instance(n, seed)
        inst["provenance"]["exported_by"] = INSTANCE_PROVENANCE_EXPORTED_BY
        target = guard_output_path(out / name)
        with open(target, "w", encoding="utf-8", newline="\r\n") as fh:
            json.dump(inst, fh, indent=1)
        written[name] = sha256_file(target)
    return written


# ---------------------------------------------------------------------------
# Core benchmark suite: cfldp-bench-core@1.0.0
# ---------------------------------------------------------------------------
SUITE_SCHEMA = "cfldp.benchmark_suite.v1"
SUITE_ID = "cfldp-bench-core"
SUITE_VERSION = "1.0.0"
SUITE_REF = f"{SUITE_ID}@{SUITE_VERSION}"
GENERATOR_VERSION = "research_rng_v1"

#: Canonical content SHA-256 of the *generated* instance for each (N, seed)
#: used by the suite (before the ``exported_by`` provenance field is added).
#: Recorded on CPython 3.12.10; regenerate only on the pinned interpreter.
GOLDEN_INSTANCE_SHA256: Dict[str, str] = {
    "9:100": "5c46701d49946a05fbb24f22c92dab86ce32f578982e5d6424545403589aec26",
    "30:100": "781c2bc43500a5e9cedb89daf1827debb3ae31df5e42ad213ec0cf84f0cfe2f4",
    "60:100": "48096e4a6724d8203707fec13586ef030268a015a2cee7a615e2bd066251ae03",
    "80:100": "9576b95af99a57840ce3fd4bb7ee1ba013be279fc54bd71ae287787f13482629",
    "100:100": "6ce58f0350f689ea9bd300e6ee190942bd4541ccdca9143cdeab3114b42522b9",
}


def _params(budget: int, epsilon: Optional[float] = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {"beta": 1.0, "lambda": 1.0, "theta": 1.0, "budget": budget}
    if epsilon is not None:
        params["epsilon"] = epsilon
    return params


def _suite_case(case_id: str, n: int, seed: int, budget: int,
                arms: Sequence[Mapping[str, Any]], tags: Sequence[str],
                epsilon: Optional[float] = None) -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "suite_ref": SUITE_REF,
        "instance_spec": {"n_customer": n, "seed": seed},
        "instance_sha256": GOLDEN_INSTANCE_SHA256[f"{n}:{seed}"],
        "params": _params(budget, epsilon),
        "arms": [dict(a) for a in arms],
        "tags": list(tags),
    }


#: The core suite (seven deterministic reference cases).  Seven
#: entries: five exact cases, boundary case N=9, and the two certificate cases
#: (N=80, epsilon 0.05 and 0.01) - "at least six cases" per plan.
SUITE_CASES: tuple = (
    _suite_case(
        "canonical-n80-s100-b5-eps005", 80, 100, 5,
        [{"kind": "exact", "exact_max_configurations": 250_000,
          "exact_time_limit_s": 15.0, "expected_configurations": 56_428}],
        ["canonical", "exact", "public"],
        epsilon=0.05,
    ),
    _suite_case(
        "n30-s100-b9-eps005", 30, 100, 9,
        [{"kind": "exact", "exact_max_configurations": 250_000,
          "exact_time_limit_s": 15.0, "expected_configurations": 20_575}],
        ["exact", "public"],
        epsilon=0.05,
    ),
    _suite_case(
        "n60-s100-b9-eps005", 60, 100, 9,
        [{"kind": "exact", "exact_max_configurations": 2_500_000,
          "exact_time_limit_s": 15.0, "expected_configurations": 2_331_542}],
        ["exact", "benchmark_only"],
        epsilon=0.05,
    ),
    _suite_case(
        "n100-s100-b5-eps005", 100, 100, 5,
        [{"kind": "exact", "exact_max_configurations": 250_000,
          "exact_time_limit_s": 15.0, "expected_configurations": 129_603}],
        ["exact", "public"],
        epsilon=0.05,
    ),
    _suite_case(
        "n9-s100-b5-eps005", 9, 100, 5,
        [{"kind": "exact", "exact_max_configurations": 250_000,
          "exact_time_limit_s": 15.0, "expected_configurations": 24}],
        ["exact", "boundary", "public"],
        epsilon=0.05,
    ),
    _suite_case(
        "certificate-n80-s100-b5-eps005", 80, 100, 5,
        [{"kind": "tla", "epsilon": 0.05, "tla_time_limit_s": 20.0,
          "expected_configurations": 56_428}],
        ["certificate", "tla"],
        epsilon=0.05,
    ),
    _suite_case(
        "certificate-n80-s100-b5-eps001", 80, 100, 5,
        [{"kind": "tla", "epsilon": 0.01, "tla_time_limit_s": 20.0,
          "expected_configurations": 56_428}],
        ["certificate", "tla"],
        epsilon=0.01,
    ),
)

#: Golden parity anchors recorded from the *unmodified* core on CPython
#: 3.12.10;
#: 0 diffs are required against these across core refactoring.
#: Shape: {case_id: {"status", "objective", "selected", ...}}; ``objective``
#: is ``exact_objective`` for exact arms and ``milp_objective`` for TLA arms.
GOLDEN_SUITE_ANCHORS: Dict[str, Dict[str, Any]] = {
    "canonical-n80-s100-b5-eps005": {
        "status": "optimal",
        "objective": 29.024730973594988,
        "selected": [[79, 1], [65, 1], [54, 4]],
    },
    "n30-s100-b9-eps005": {
        "status": "optimal",
        "objective": 26.935310387513017,
        "selected": [[5, 4], [6, 4], [13, 4]],
    },
    "n60-s100-b9-eps005": {
        "status": "optimal",
        "objective": 37.105787943619184,
        "selected": [[30, 4], [50, 4], [23, 4]],
    },
    "n100-s100-b5-eps005": {
        "status": "optimal",
        "objective": 32.829346701958144,
        "selected": [[99, 4], [69, 1], [34, 1]],
    },
    "n9-s100-b5-eps005": {
        "status": "optimal",
        "objective": 6.315997975961325,
        "selected": [[8, 4], [4, 2]],
    },
    "certificate-n80-s100-b5-eps005": {
        "status": "optimal",
        "objective": 31.369670507054586,
        "true_objective": 29.024730973594988,
        "selected": [[79, 1], [65, 1], [54, 4]],
        "segments_sha256": "26e9e54fbf7bfd930b23aefb70317ce3f1b762150c241ee601bf6fec3640dcff",
    },
    "certificate-n80-s100-b5-eps001": {
        "status": "optimal",
        "objective": 30.00435660112571,
        "true_objective": 29.024730973594988,
        "selected": [[79, 1], [65, 1], [54, 4]],
        "segments_sha256": "cf180788e5bdba102e995b01f3474b16e7a868489258ae6e2cc812ca5cf20acb",
    },
}


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text for hashing (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hashable(obj: Any) -> Any:
    """Convert mappings with non-string keys (e.g. segment dicts) into sorted lists."""
    if isinstance(obj, Mapping):
        items = sorted(obj.items(), key=lambda kv: (type(kv[0]).__name__, repr(kv[0])))
        return [[_key_repr(k), _hashable(v)] for k, v in items]
    if isinstance(obj, (list, tuple)):
        return [_hashable(v) for v in obj]
    return obj


def _key_repr(key: Any) -> str:
    if isinstance(key, str):
        return key
    return repr(key)


def canonical_json_sha256(obj: Any) -> str:
    """SHA-256 of :func:`canonical_json` text (or :func:`_hashable` for odd keys)."""
    try:
        text = canonical_json(obj)
    except TypeError:
        text = canonical_json(_hashable(obj))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _suite_body() -> Dict[str, Any]:
    return {
        "schema": SUITE_SCHEMA,
        "suite_id": SUITE_ID,
        "suite_version": SUITE_VERSION,
        "suite_ref": SUITE_REF,
        "generator_version": GENERATOR_VERSION,
        "cases": [dict(c) for c in SUITE_CASES],
    }


def suite_sha256(suite: Optional[Mapping[str, Any]] = None) -> str:
    """Content SHA-256 of the suite (cases + version metadata, no volatile fields)."""
    if suite is None:
        return canonical_json_sha256(_suite_body())
    body = {
        "schema": suite.get("schema"),
        "suite_id": suite.get("suite_id"),
        "suite_version": suite.get("suite_version"),
        "suite_ref": suite.get("suite_ref"),
        "generator_version": suite.get("generator_version"),
        "cases": suite.get("cases"),
    }
    return canonical_json_sha256(body)


def core_suite() -> Dict[str, Any]:
    """Return the deterministic ``cfldp-bench-core@1.0.0`` registry payload.

    ``suite_sha256`` pins the content (suite metadata + cases).
    ``python_version`` is recorded as provenance, not hashed; the unpinned
    interpreter warning is deliberately *not* raised here (tests do that).
    ``created_at_utc`` is intentionally absent: this registry is a constant.
    """
    suite = _suite_body()
    suite["suite_sha256"] = suite_sha256(suite)
    suite["python_version"] = platform.python_version()
    return suite


def validate_suite(suite: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a ``cfldp.benchmark_suite.v1`` payload; return it.

    Checks schema, suite identity, case-level required fields (exactly one of
    ``instance_spec`` / ``instance_path``), uniqueness of ``case_id`` and the
    ``suite_sha256`` content pin.
    """
    if not isinstance(suite, Mapping):
        raise SuiteValidationError("suite must be a JSON object")
    if suite.get("schema") != SUITE_SCHEMA:
        raise SuiteValidationError(f"unsupported suite schema: {suite.get('schema')!r}")
    if suite.get("suite_id") != SUITE_ID or str(suite.get("suite_version")) != SUITE_VERSION:
        raise SuiteValidationError("unexpected suite identity")
    cases = suite.get("cases")
    if not isinstance(cases, list) or len(cases) < 6:
        raise SuiteValidationError("suite must list at least 6 cases")
    seen = set()
    for case in cases:
        if not isinstance(case, Mapping):
            raise SuiteValidationError("case must be an object")
        cid = case.get("case_id")
        if not isinstance(cid, str) or not cid:
            raise SuiteValidationError("case_id missing")
        if cid in seen:
            raise SuiteValidationError(f"duplicate case_id: {cid}")
        seen.add(cid)
        has_spec = "instance_spec" in case and case.get("instance_spec") is not None
        has_path = "instance_path" in case and case.get("instance_path") is not None
        if has_spec == has_path:
            raise SuiteValidationError(
                f"case {cid}: exactly one of instance_spec / instance_path is required")
        for key in ("instance_sha256", "params", "arms", "tags"):
            if key not in case:
                raise SuiteValidationError(f"case {cid}: missing field {key!r}")
        if not isinstance(case.get("arms"), list) or not case["arms"]:
            raise SuiteValidationError(f"case {cid}: arms must be a non-empty list")
    want = suite.get("suite_sha256")
    if want is not None and want != suite_sha256(suite):
        raise SuiteValidationError("suite_sha256 does not match the suite content")
    return dict(suite)


def load_suite(source: Any) -> Dict[str, Any]:
    """Load a suite JSON file (path) or mapping and validate it."""
    if isinstance(source, Mapping):
        return validate_suite(source)
    path = Path(source)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SuiteValidationError(f"cannot read suite {path}: {exc}") from exc
    return validate_suite(payload)


def write_suite_json(path: Any, suite: Optional[Mapping[str, Any]] = None) -> Path:
    """Write the suite payload to a guarded output path (deterministic text)."""
    payload = core_suite() if suite is None else dict(suite)
    target = guard_output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return target


# ---------------------------------------------------------------------------
# Suite runner (accepts any core module object)
# ---------------------------------------------------------------------------
_RUNNER_DEFAULTS = {
    "exact_time_limit_s": 15.0,
    "tla_time_limit_s": 20.0,
}


def _core(core: Optional[Any] = None) -> Any:
    if core is not None:
        return core
    from . import cfldp  # local import so a scratch core can be injected
    return cfldp


def _arm_exact(case: Mapping[str, Any], arm: Mapping[str, Any], core: Any, model: Any,
               overrides: Mapping[str, Any]) -> Dict[str, Any]:
    limits = BenchmarkLimits.for_arm(case, arm, overrides)  # CLI/suite-only limits
    cap = limits.exact_max_configurations
    tlim = limits.exact_time_limit_s
    t0 = time.perf_counter()
    res = core.solve_exact_exhaustive(model, max_configurations=cap, time_limit=tlim)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    selected = [[int(s["site"]), int(s["scenario"])] for s in res.get("selected", [])]
    return {
        "kind": "exact",
        "exact_max_configurations": cap,
        "exact_time_limit_s": tlim,
        "expected_configurations": arm.get("expected_configurations"),
        "status": res.get("status"),
        "certified": bool(res.get("certified", False)),
        "objective": res.get("exact_objective"),
        "selected": selected,
        "nodes_visited": res.get("nodes_visited"),
        "pruned_nodes": res.get("pruned_nodes"),
        "bound_checks": res.get("bound_checks"),
        "leaves_evaluated": res.get("leaves_evaluated"),
        "scenario_representatives": res.get("scenario_representatives"),
        "estimated_configurations": res.get("estimated_configurations"),
        "message": res.get("message"),
        "solver_version": res.get("solver_version"),
        "elapsed_ms": round(elapsed_ms, 3),
    }


def _arm_tla(case: Mapping[str, Any], arm: Mapping[str, Any], core: Any, model: Any,
             overrides: Mapping[str, Any]) -> Dict[str, Any]:
    eps = float(arm.get("epsilon", case.get("params", {}).get("epsilon", 0.05)))
    limits = BenchmarkLimits.for_arm(case, arm, overrides)  # CLI/suite-only limits
    tlim = limits.tla_time_limit_s
    t0 = time.perf_counter()
    segments = core.tla_segments(model, eps)
    seg_sha = canonical_json_sha256(segments)
    res = core.solve_tla_milp(model, segments, eps, time_limit=tlim)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ev = res.get("evaluation") or {}
    selected = [[int(s["site"]), int(s["scenario"])] for s in res.get("selected", [])]
    return {
        "kind": "tla",
        "epsilon": eps,
        "tla_time_limit_s": tlim,
        "expected_configurations": arm.get("expected_configurations"),
        "status": res.get("status"),
        "certified": bool(res.get("status") == "optimal" and res.get("mip_gap") is not None
                          and res.get("mip_gap", 1.0) <= 1e-4),
        "objective": res.get("milp_objective"),
        "true_objective": ev.get("true_objective"),
        "legacy_additive_metric": ev.get("legacy_additive_metric"),
        "budget_used": ev.get("budget_used"),
        "facility_count": ev.get("facility_count"),
        "selected": selected,
        "total_segments": segments.get("total_segments"),
        "segments_sha256": seg_sha,
        "mip_gap": res.get("mip_gap"),
        "mip_node_count": res.get("mip_node_count"),
        "message": res.get("message"),
        "solver_version": res.get("solver_version"),
        "elapsed_ms": round(elapsed_ms, 3),
    }


def run_core_suite(core: Optional[Any] = None, only: Optional[Iterable[str]] = None,
                   exact_time_limit_s: Optional[float] = None,
                   tla_time_limit_s: Optional[float] = None) -> Dict[str, Any]:
    """Run the core benchmark suite and return a deterministic result payload.

    ``core`` may be any module exposing the cfldp API (used to run the same
    suite against a baseline core object).  Timing fields are recorded but are
    ignored by :func:`parity_view` / :func:`compare_parity`.
    """
    c = _core(core)
    overrides: Dict[str, Any] = {}
    if exact_time_limit_s is not None:
        overrides["exact_time_limit_s"] = exact_time_limit_s
    if tla_time_limit_s is not None:
        overrides["tla_time_limit_s"] = tla_time_limit_s
    wanted = set(only) if only is not None else None
    cases_out: List[Dict[str, Any]] = []
    for case in SUITE_CASES:
        if wanted is not None and case["case_id"] not in wanted:
            continue
        spec = case["instance_spec"]
        n = int(spec["n_customer"])
        seed = int(spec["seed"])
        params = dict(case["params"])
        budget = int(params["budget"])
        t_case = time.perf_counter()
        inst = c.generate_instance(n, seed)
        instance_sha = canonical_json_sha256(inst)
        model = c.build_model(inst, float(params.get("beta", 1.0)),
                              float(params["lambda"]), float(params["theta"]), budget)
        costs = [s["cost"] for s in model.scenario_table]
        configurations = c.count_configurations(len(model.site_ids), budget, costs)
        arms_out = []
        for arm in case["arms"]:
            if arm["kind"] == "exact":
                arms_out.append(_arm_exact(case, arm, c, model, overrides))
            elif arm["kind"] == "tla":
                arms_out.append(_arm_tla(case, arm, c, model, overrides))
            else:
                raise SuiteValidationError(f"unknown arm kind in {case['case_id']}: {arm['kind']!r}")
        cases_out.append({
            "case_id": case["case_id"],
            "suite_ref": SUITE_REF,
            "instance_spec": {"n_customer": n, "seed": seed},
            "instance_sha256": instance_sha,
            "instance_sha256_matches": instance_sha == case["instance_sha256"],
            "params": params,
            "tags": list(case["tags"]),
            "configurations": configurations,
            "arms": arms_out,
            "elapsed_ms": round((time.perf_counter() - t_case) * 1000.0, 3),
        })
    suite = core_suite()
    result: Dict[str, Any] = {
        "schema": "cfldp.core_suite_result.v1",
        "suite_ref": SUITE_REF,
        "suite_sha256": suite["suite_sha256"],
        "generator_version": GENERATOR_VERSION,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "core_module": getattr(c, "__name__", str(c)),
        "core_file": str(getattr(c, "__file__", "")),
        "core_sha256": sha256_file(c.__file__) if getattr(c, "__file__", None) else None,
        "ran_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cases": cases_out,
    }
    return result


#: Volatile keys ignored by the parity comparison (timings, identity, run stamp).
IGNORED_PARITY_KEYS = frozenset({
    "elapsed_ms", "ran_at_utc", "core_file", "core_sha256", "core_module",
    "time_ms", "wall_ms", "mip_gap", "mip_node_count",
    "tla_build_time_ms", "milp_solve_time_ms", "solver_version",
})


def parity_view(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip volatile fields from a suite result for deterministic comparison."""
    def clean(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {k: clean(v) for k, v in obj.items() if k not in IGNORED_PARITY_KEYS}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj
    return clean(dict(result))


def compare_parity(baseline: Mapping[str, Any], candidate: Mapping[str, Any],
                   atol: float = 1e-12) -> List[Dict[str, Any]]:
    """Return the list of differing leaf paths between two parity views.

    Numeric values compare with absolute tolerance ``atol`` (1e-12: floats are
    reproduced by the same arithmetic; only representation-level noise allowed).
    """
    diffs: List[Dict[str, Any]] = []

    def walk(a: Any, b: Any, path: str) -> None:
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            for key in sorted(set(a) | set(b)):
                if key not in a:
                    diffs.append({"path": f"{path}.{key}", "baseline": "<missing>", "candidate": b[key]})
                elif key not in b:
                    diffs.append({"path": f"{path}.{key}", "baseline": a[key], "candidate": "<missing>"})
                else:
                    walk(a[key], b[key], f"{path}.{key}")
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append({"path": f"{path}.length", "baseline": len(a), "candidate": len(b)})
                return
            for idx, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{idx}]")
            return
        if isinstance(a, bool) or isinstance(b, bool):
            if a is not b:
                diffs.append({"path": path, "baseline": a, "candidate": b})
            return
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(float(a) - float(b)) > atol:
                diffs.append({"path": path, "baseline": a, "candidate": b})
            return
        if a != b:
            diffs.append({"path": path, "baseline": a, "candidate": b})

    walk(parity_view(baseline), parity_view(candidate), "suite")
    return diffs


# ---------------------------------------------------------------------------
# Guarded helper: protected baseline snapshot
# ---------------------------------------------------------------------------
def guard_snapshot(root: Optional[Any] = None) -> Dict[str, Any]:
    """Return the protected + bundled hashes in one JSON-friendly mapping."""
    return {
        "protected": assert_protected_unchanged(root=root),
        "bundled_instances": assert_canonical_instances_unchanged(),
    }


# ---------------------------------------------------------------------------
# Bundle manifest (`cfldp.bundle_manifest.v1`), `--check` class split,
# benchmark records (`cfldp.benchmark_result.v1`) and cap isolation
# ---------------------------------------------------------------------------
MANIFEST_SCHEMA = "cfldp.bundle_manifest.v1"
BENCHMARK_RESULT_SCHEMA = "cfldp.benchmark_result.v1"
BUNDLE_CHECK_SCHEMA = "cfldp.bundle_check.v1"
ARTIFACT_CLASS_DETERMINISTIC = "deterministic_regenerable"
ARTIFACT_CLASS_OBSERVATION = "recorded_observation"
ARTIFACT_CLASSES = (ARTIFACT_CLASS_DETERMINISTIC, ARTIFACT_CLASS_OBSERVATION)
MANIFEST_FILENAME = "manifest.json"
CORE_BUNDLE_ID = "cfldp-bench-core-bundle"

#: Public exact-enumeration caps (250k default / 600k hard;
#: 2.5M benchmark-only).  ``server.py`` mirrors the public hard cap and never
#: accepts more; the 2.5M ceiling is reachable only through :class:`BenchmarkLimits`
#: and the pipeline CLI.
PUBLIC_EXACT_CAP_DEFAULT = 250_000
PUBLIC_EXACT_CAP_HARD = 600_000
BENCHMARK_ONLY_EXACT_CAP = 2_500_000

#: The ONLY keys ignored when a ``deterministic_regenerable`` artifact is
#: regenerated and byte-compared (documented volatile timestamps).  Every
#: other byte (including whitespace and key order) must match.
VOLATILE_TIMESTAMP_KEYS = (
    "ran_at_utc",
    "generated_at_utc",
    "created_at_utc",
    "measured_at_utc",
)

#: Regeneration kinds known to :func:`regenerate_artifact`.
REGENERATE_KINDS = ("canonical_instance", "core_suite")


class ManifestError(ValueError):
    """Malformed bundle manifest / bundle metadata."""


class BenchmarkRecordError(ValueError):
    """Malformed ``cfldp.benchmark_result.v1`` record or content hash mismatch."""


class CapIsolationError(ValueError):
    """A public / benchmark-only exact cap crossed its allowed boundary."""


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _as_exact_int(value: Any, name: str = "exact_cap") -> int:
    if isinstance(value, bool):
        raise CapIsolationError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == value and value.is_integer():
        return int(value)
    raise CapIsolationError(f"{name} must be an integer")


def resolve_public_exact_cap(requested: Any = None, *,
                             default: int = PUBLIC_EXACT_CAP_DEFAULT,
                             hard: int = PUBLIC_EXACT_CAP_HARD) -> int:
    """Resolve a PUBLIC exact-enumeration cap: missing -> 250k, >hard -> reject.

    Unlike the legacy canonical ``/api/solve`` clamp helper, a request above
    the public hard cap (600,000) raises :class:`CapIsolationError` so the
    public route can reject it with HTTP 400.  The benchmark-only 2.5M path is
    never reachable through this function (CLI :class:`BenchmarkLimits` only).
    """
    if requested is None:
        return int(default)
    value = _as_exact_int(requested, "exact_cap")
    if value < 1:
        raise CapIsolationError("exact_cap must be >= 1")
    if value > int(hard):
        raise CapIsolationError(
            f"exact_cap {value} exceeds the public hard cap {int(hard)}; "
            "benchmark-only caps are CLI-only")
    return value


@dataclass(frozen=True)
class BenchmarkLimits:
    """Benchmark/CLI-only limits (never used by the public server path).

    ``benchmark_only=True`` is required for any cap above the public hard cap
    ``PUBLIC_EXACT_CAP_HARD`` (600,000); the absolute ceiling is
    ``BENCHMARK_ONLY_EXACT_CAP`` (2,500,000, the suite's benchmark-only n60
    case).  Public traffic goes through :func:`resolve_public_exact_cap`
    (<= 600,000) and ``server.py`` never references this class.
    """

    exact_max_configurations: int = PUBLIC_EXACT_CAP_DEFAULT
    exact_time_limit_s: float = 15.0
    tla_time_limit_s: float = 20.0
    benchmark_only: bool = False

    def __post_init__(self) -> None:
        cap = _as_exact_int(self.exact_max_configurations, "exact_max_configurations")
        if cap < 1:
            raise CapIsolationError("exact_max_configurations must be >= 1")
        if cap > BENCHMARK_ONLY_EXACT_CAP:
            raise CapIsolationError(
                f"exact_max_configurations {cap} exceeds the benchmark-only ceiling "
                f"{BENCHMARK_ONLY_EXACT_CAP}")
        if cap > PUBLIC_EXACT_CAP_HARD and not bool(self.benchmark_only):
            raise CapIsolationError(
                f"exact_max_configurations {cap} exceeds the public hard cap "
                f"{PUBLIC_EXACT_CAP_HARD}; set benchmark_only=True (CLI/benchmark use only)")
        if not (float(self.exact_time_limit_s) > 0.0) or not (float(self.tla_time_limit_s) > 0.0):
            raise CapIsolationError("benchmark time limits must be > 0")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "exact_max_configurations": int(self.exact_max_configurations),
            "exact_time_limit_s": float(self.exact_time_limit_s),
            "tla_time_limit_s": float(self.tla_time_limit_s),
            "benchmark_only": bool(self.benchmark_only),
            "public_exact_cap_hard": PUBLIC_EXACT_CAP_HARD,
            "benchmark_only_exact_cap": BENCHMARK_ONLY_EXACT_CAP,
        }

    @classmethod
    def for_arm(cls, case: Mapping[str, Any], arm: Mapping[str, Any],
                overrides: Optional[Mapping[str, Any]] = None) -> "BenchmarkLimits":
        """Build limits for a suite case arm (suite runner / CLI path only)."""
        ov = dict(overrides or {})
        cap = _as_exact_int(arm.get("exact_max_configurations", PUBLIC_EXACT_CAP_DEFAULT),
                            "exact_max_configurations")
        only = bool("benchmark_only" in (case.get("tags") or []))
        if cap > PUBLIC_EXACT_CAP_HARD and not only:
            raise CapIsolationError(
                f"case {case.get('case_id')!r}: cap {cap} above the public hard cap "
                "requires the 'benchmark_only' tag")
        return cls(
            exact_max_configurations=cap,
            exact_time_limit_s=float(ov.get("exact_time_limit_s",
                                            arm.get("exact_time_limit_s", 15.0))),
            tla_time_limit_s=float(ov.get("tla_time_limit_s",
                                          arm.get("tla_time_limit_s", 20.0))),
            benchmark_only=only or cap > PUBLIC_EXACT_CAP_HARD,
        )


# -- documented volatile timestamps + byte compare --------------------------
_VOLATILE_TS_RE = re.compile(
    rb'("(?:' + b"|".join(k.encode("ascii") for k in VOLATILE_TIMESTAMP_KEYS)
    + rb')"\s*:\s*)"(?:[^"\\]|\\.)*"'
)


def mask_volatile_timestamps(data: bytes) -> bytes:
    """Mask only the values of the documented volatile timestamp keys.

    Raw bytes are preserved everywhere else, so
    :func:`bytes_equal_ignoring_volatile_timestamps` is a byte comparison that
    ignores exactly :data:`VOLATILE_TIMESTAMP_KEYS` (string values).
    """
    return _VOLATILE_TS_RE.sub(rb'\1"<volatile-timestamp>"', bytes(data))


def bytes_equal_ignoring_volatile_timestamps(a: bytes, b: bytes) -> bool:
    """Byte compare two artifacts ignoring only documented volatile timestamps."""
    return mask_volatile_timestamps(a) == mask_volatile_timestamps(b)


def first_differing_byte(a: bytes, b: bytes) -> Optional[int]:
    """Index of the first differing byte between two byte strings (None if equal)."""
    for idx, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return idx
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


# -- benchmark records: cfldp.benchmark_result.v1 ---------------------------
BENCHMARK_RECORD_REQUIRED_FIELDS = (
    "schema", "record_id", "suite_ref", "suite_sha256", "case_id",
    "instance_spec", "instance_sha256", "params", "arm", "status",
    "certified", "objective", "true_objective", "selected",
    "configurations", "expected_configurations", "elapsed_ms",
    "limits", "solver", "environment", "provenance", "ran_at_utc",
    "content_sha256",
)


def benchmark_record_content(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Record content hashed by ``content_sha256`` (volatile keys excluded)."""
    return {
        k: v for k, v in dict(record).items()
        if k not in VOLATILE_TIMESTAMP_KEYS and k != "content_sha256"
    }


def benchmark_record_sha256(record: Mapping[str, Any]) -> str:
    """Canonical SHA-256 of a benchmark record's non-volatile content."""
    return canonical_json_sha256(benchmark_record_content(record))


def validate_benchmark_record(record: Any) -> Dict[str, Any]:
    """Validate a complete ``cfldp.benchmark_result.v1`` record; return it.

    Raises :class:`BenchmarkRecordError` on missing fields, wrong types,
    cap-isolation violations, or a ``content_sha256`` mismatch (tamper).
    """
    if not isinstance(record, Mapping):
        raise BenchmarkRecordError("benchmark record must be a JSON object")
    missing = [k for k in BENCHMARK_RECORD_REQUIRED_FIELDS if k not in record]
    if missing:
        raise BenchmarkRecordError("benchmark record missing fields: " + ", ".join(missing))
    if record.get("schema") != BENCHMARK_RESULT_SCHEMA:
        raise BenchmarkRecordError(
            f"unsupported benchmark record schema: {record.get('schema')!r}")
    for key in ("record_id", "case_id", "status", "suite_ref", "instance_sha256",
                "suite_sha256", "ran_at_utc"):
        val = record.get(key)
        if not isinstance(val, str) or not val:
            raise BenchmarkRecordError(f"benchmark record {key} must be a non-empty string")
    if len(record["suite_sha256"]) != 64:
        raise BenchmarkRecordError("suite_sha256 must be a 64-hex digest")
    if not isinstance(record.get("certified"), bool):
        raise BenchmarkRecordError("certified must be a boolean")
    for key in ("objective", "true_objective"):
        val = record.get(key)
        if val is not None and not _is_finite_number(val):
            raise BenchmarkRecordError(f"{key} must be null or a finite number")
    selected = record.get("selected")
    if not isinstance(selected, list):
        raise BenchmarkRecordError("selected must be a list")
    for pair in selected:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise BenchmarkRecordError("selected entries must be [site_id, scenario_id] pairs")
        if not (_is_int_not_bool(pair[0]) or isinstance(pair[0], str)) \
                or not _is_int_not_bool(pair[1]):
            raise BenchmarkRecordError(
                "selected entries must be [site_id (int|str), scenario_id (int)]")
    if not _is_int_not_bool(record.get("configurations")) or int(record["configurations"]) < 0:
        raise BenchmarkRecordError("configurations must be a non-negative integer")
    exp = record.get("expected_configurations")
    if exp is not None and (not _is_int_not_bool(exp) or int(exp) < 0):
        raise BenchmarkRecordError("expected_configurations must be null or a non-negative integer")
    if not _is_finite_number(record.get("elapsed_ms")) or float(record["elapsed_ms"]) < 0.0:
        raise BenchmarkRecordError("elapsed_ms must be a finite non-negative number")
    arm = record.get("arm")
    if not isinstance(arm, Mapping) or arm.get("kind") not in ("exact", "tla"):
        raise BenchmarkRecordError("arm.kind must be 'exact' or 'tla'")
    limits = record.get("limits")
    if not isinstance(limits, Mapping):
        raise BenchmarkRecordError("limits must be an object")
    if limits.get("public_exact_cap_hard") != PUBLIC_EXACT_CAP_HARD:
        raise BenchmarkRecordError(
            f"limits.public_exact_cap_hard must be {PUBLIC_EXACT_CAP_HARD}")
    if limits.get("benchmark_only_cap") != BENCHMARK_ONLY_EXACT_CAP:
        raise BenchmarkRecordError(
            f"limits.benchmark_only_cap must be {BENCHMARK_ONLY_EXACT_CAP}")
    cap = limits.get("exact_max_configurations")
    if not _is_int_not_bool(cap) or not (1 <= int(cap) <= BENCHMARK_ONLY_EXACT_CAP):
        raise BenchmarkRecordError("limits.exact_max_configurations out of range")
    if int(cap) > PUBLIC_EXACT_CAP_HARD and not bool(limits.get("benchmark_only")):
        raise BenchmarkRecordError(
            "limits: an exact cap above the public hard cap must be benchmark_only")
    for key in ("instance_spec", "params", "solver", "environment", "provenance"):
        if not isinstance(record.get(key), Mapping) or not record.get(key):
            raise BenchmarkRecordError(f"{key} must be a non-empty object")
    if not record["provenance"].get("generator"):
        raise BenchmarkRecordError("provenance.generator is required")
    want = benchmark_record_sha256(record)
    if record.get("content_sha256") != want:
        raise BenchmarkRecordError(
            f"content_sha256 mismatch (record content hashes to {want})")
    return dict(record)


def make_benchmark_record(case: Mapping[str, Any], arm: Mapping[str, Any], *,
                          configurations: int, status: str, certified: bool,
                          objective: Any, true_objective: Any,
                          selected: Sequence[Sequence[Any]],
                          elapsed_ms: float,
                          limits: Optional[Mapping[str, Any]] = None,
                          solver_version: Any = None,
                          expected_configurations: Any = None,
                          environment: Optional[Mapping[str, Any]] = None,
                          ran_at_utc: Optional[str] = None,
                          generator_version: str = GENERATOR_VERSION) -> Dict[str, Any]:
    """Build a complete ``cfldp.benchmark_result.v1`` record (schema + hash)."""
    kind = str(arm.get("kind"))
    if kind not in ("exact", "tla"):
        raise BenchmarkRecordError(f"unsupported arm kind: {kind!r}")
    cap = _as_exact_int(arm.get("exact_max_configurations", PUBLIC_EXACT_CAP_DEFAULT),
                        "exact_max_configurations")
    benchmark_only = bool("benchmark_only" in (case.get("tags") or []))
    if limits is None:
        limits = {
            "public_exact_cap_default": PUBLIC_EXACT_CAP_DEFAULT,
            "public_exact_cap_hard": PUBLIC_EXACT_CAP_HARD,
            "benchmark_only_cap": BENCHMARK_ONLY_EXACT_CAP,
            "exact_max_configurations": cap,
            "exact_time_limit_s": arm.get("exact_time_limit_s"),
            "tla_time_limit_s": arm.get("tla_time_limit_s"),
            "benchmark_only": benchmark_only,
        }
    exp_cfg = (expected_configurations if expected_configurations is not None
               else arm.get("expected_configurations"))
    record: Dict[str, Any] = {
        "schema": BENCHMARK_RESULT_SCHEMA,
        "record_id": f"{case['case_id']}--{kind}",
        "suite_ref": case.get("suite_ref", SUITE_REF),
        "suite_sha256": suite_sha256(),
        "case_id": case["case_id"],
        "instance_spec": dict(case.get("instance_spec") or {}),
        "instance_sha256": case.get("instance_sha256"),
        "params": dict(case.get("params") or {}),
        "arm": {
            "kind": kind,
            "epsilon": arm.get("epsilon", (case.get("params") or {}).get("epsilon")),
            "exact_max_configurations": cap if kind == "exact" else None,
            "exact_time_limit_s": arm.get("exact_time_limit_s") if kind == "exact" else None,
            "tla_time_limit_s": arm.get("tla_time_limit_s") if kind == "tla" else None,
            "expected_configurations": exp_cfg,
            "benchmark_only": benchmark_only,
        },
        "status": str(status),
        "certified": bool(certified),
        "objective": objective,
        "true_objective": true_objective,
        "selected": [[p[0], p[1]] for p in selected],
        "configurations": int(configurations),
        "expected_configurations": exp_cfg,
        "elapsed_ms": float(elapsed_ms),
        "limits": dict(limits),
        "solver": {
            "solver_version": solver_version,
            "mip_gap": arm.get("mip_gap"),
            "mip_node_count": arm.get("mip_node_count"),
        },
        "environment": dict(environment or {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        }),
        "provenance": {
            "generator": "prototype/core/pipeline.py::benchmark_record",
            "generator_version": generator_version,
            "suite_ref": case.get("suite_ref", SUITE_REF),
        },
        "ran_at_utc": ran_at_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    record["content_sha256"] = benchmark_record_sha256(record)
    return validate_benchmark_record(record)


def benchmark_records_from_suite_result(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Convert a ``cfldp.core_suite_result.v1`` payload into benchmark records."""
    records: List[Dict[str, Any]] = []
    env = {
        "python_version": result.get("python_version"),
        "platform": result.get("platform"),
        "core_module": result.get("core_module"),
        "core_sha256": result.get("core_sha256"),
    }
    for case in result.get("cases", []):
        for arm in case.get("arms", []):
            kind = arm.get("kind")
            if kind not in ("exact", "tla"):
                continue
            objective = arm.get("objective")
            true_obj = arm.get("true_objective") if kind == "tla" else arm.get("objective")
            case_meta = {
                "case_id": case["case_id"],
                "suite_ref": case.get("suite_ref", result.get("suite_ref", SUITE_REF)),
                "instance_spec": case.get("instance_spec", {}),
                "instance_sha256": case.get("instance_sha256"),
                "params": case.get("params", {}),
                "tags": case.get("tags", []),
            }
            arm_for_record = dict(arm)
            arm_for_record.setdefault("exact_max_configurations", PUBLIC_EXACT_CAP_DEFAULT)
            rec = make_benchmark_record(
                case_meta, arm_for_record,
                configurations=int(case.get("configurations", 0)),
                status=arm.get("status"),
                certified=bool(arm.get("certified", False)),
                objective=objective,
                true_objective=true_obj,
                selected=arm.get("selected", []),
                elapsed_ms=float(arm.get("elapsed_ms", 0.0)),
                solver_version=arm.get("solver_version"),
                expected_configurations=arm.get("expected_configurations"),
                environment=env,
                ran_at_utc=result.get("ran_at_utc"),
            )
            suite_sha = result.get("suite_sha256")
            if suite_sha and suite_sha != rec["suite_sha256"]:
                rec["suite_sha256"] = suite_sha
                rec["content_sha256"] = benchmark_record_sha256(rec)
                validate_benchmark_record(rec)
            records.append(rec)
    return records


# -- manifest + class-split verification ------------------------------------
def _manifest_entry_path(path: Any) -> str:
    text = str(path) if path is not None else ""
    if not text or "\\" in text or text.startswith("/") or ":" in text:
        raise ManifestError(f"unsafe manifest artifact path: {text!r}")
    pp = PurePosixPath(text)
    if any(part in ("", ".", "..") for part in pp.parts):
        raise ManifestError(f"unsafe manifest artifact path: {text!r}")
    return pp.as_posix()


def _bundle_files(base: Path, manifest_name: str = MANIFEST_FILENAME) -> List[str]:
    out: List[str] = []
    if not base.is_dir():
        return out
    for p in sorted(base.rglob("*")):
        if p.is_file():
            rel = p.relative_to(base).as_posix()
            if rel == manifest_name:
                continue
            out.append(rel)
    return out


def validate_manifest(manifest: Any) -> Dict[str, Any]:
    """Validate a ``cfldp.bundle_manifest.v1`` payload; raise ManifestError."""
    if not isinstance(manifest, Mapping):
        raise ManifestError("manifest must be a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ManifestError(f"unsupported manifest schema: {manifest.get('schema')!r}")
    if not isinstance(manifest.get("bundle_id"), str) or not manifest["bundle_id"]:
        raise ManifestError("bundle_id is required")
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ManifestError("entries must be a list")
    if manifest.get("files_covered") != len(entries):
        raise ManifestError("files_covered does not equal the number of entries")
    seen = set()
    for raw in entries:
        if not isinstance(raw, Mapping):
            raise ManifestError("manifest entry must be an object")
        rel = _manifest_entry_path(raw.get("path"))
        if rel in seen:
            raise ManifestError(f"duplicate manifest entry path: {rel}")
        seen.add(rel)
        cls = raw.get("artifact_class")
        if cls not in ARTIFACT_CLASSES:
            raise ManifestError(f"{rel}: invalid artifact_class {cls!r}")
        sha = raw.get("sha256")
        if (not isinstance(sha, str) or len(sha) != 64
                or any(c not in "0123456789abcdef" for c in sha)):
            raise ManifestError(f"{rel}: sha256 must be a 64-char lowercase hex digest")
        nbytes = raw.get("bytes")
        if not _is_int_not_bool(nbytes) or nbytes < 0:
            raise ManifestError(f"{rel}: bytes must be a non-negative integer")
        regen = raw.get("regenerate")
        if cls == ARTIFACT_CLASS_DETERMINISTIC:
            if not isinstance(regen, Mapping) or regen.get("kind") not in REGENERATE_KINDS:
                raise ManifestError(f"{rel}: deterministic entry needs a known regenerate spec")
            if regen["kind"] == "canonical_instance":
                if not _is_int_not_bool(regen.get("n")) or not _is_int_not_bool(regen.get("seed")):
                    raise ManifestError(f"{rel}: canonical_instance regenerate needs integer n/seed")
        else:
            if regen is not None:
                raise ManifestError(
                    f"{rel}: recorded_observation entries are never regenerated "
                    "(regenerate must be null)")
            schema = raw.get("schema")
            if schema is not None and schema != BENCHMARK_RESULT_SCHEMA:
                raise ManifestError(f"{rel}: unknown observation schema {schema!r}")
    return dict(manifest)


def build_bundle_manifest(bundle_dir: Any, entries: Sequence[Mapping[str, Any]], *,
                          bundle_id: str = CORE_BUNDLE_ID,
                          bundle_version: str = "1.0.0",
                          manifest_name: str = MANIFEST_FILENAME,
                          generated_at_utc: Optional[str] = None,
                          license_info: Optional[Mapping[str, Any]] = None,
                          require_coverage: bool = True) -> Dict[str, Any]:
    """Hash an emitted bundle and return its ``cfldp.bundle_manifest.v1`` payload.

    ``entries`` lists ``{"path", "artifact_class", "schema"?, "regenerate"?}``.
    With ``require_coverage=True`` (default) every emitted file under
    ``bundle_dir`` except the manifest itself must be listed exactly once, and
    every listed file must exist -> the manifest covers 100% of emitted files.
    """
    base = Path(bundle_dir)
    if not base.is_dir():
        raise ManifestError(f"bundle directory not found: {base}")
    out_entries: List[Dict[str, Any]] = []
    seen = set()
    for raw in entries:
        if not isinstance(raw, Mapping):
            raise ManifestError("manifest entry must be an object")
        rel = _manifest_entry_path(raw.get("path"))
        if rel in seen:
            raise ManifestError(f"duplicate manifest entry path: {rel}")
        seen.add(rel)
        cls = raw.get("artifact_class")
        if cls not in ARTIFACT_CLASSES:
            raise ManifestError(f"{rel}: invalid artifact_class {cls!r}")
        target = base / rel
        if not target.is_file():
            raise ManifestError(f"{rel}: listed artifact does not exist")
        regen = raw.get("regenerate")
        if cls == ARTIFACT_CLASS_DETERMINISTIC:
            if not isinstance(regen, Mapping) or not regen.get("kind"):
                raise ManifestError(
                    f"{rel}: deterministic_regenerable entries require a regenerate spec")
            out_entries.append({
                "path": rel, "artifact_class": cls,
                "sha256": sha256_file(target), "bytes": int(target.stat().st_size),
                "schema": raw.get("schema"), "regenerate": dict(regen),
            })
        else:
            if regen is not None:
                raise ManifestError(
                    f"{rel}: recorded_observation entries must set regenerate=null")
            out_entries.append({
                "path": rel, "artifact_class": cls,
                "sha256": sha256_file(target), "bytes": int(target.stat().st_size),
                "schema": raw.get("schema"), "regenerate": None,
            })
    out_entries.sort(key=lambda e: e["path"])
    if require_coverage:
        uncovered = [rel for rel in _bundle_files(base, manifest_name) if rel not in seen]
        if uncovered:
            raise ManifestError(
                "manifest does not cover every emitted file: " + ", ".join(uncovered))
    payload: Dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "bundle_id": str(bundle_id),
        "bundle_version": str(bundle_version),
        "generated_at_utc": generated_at_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifact_classes": list(ARTIFACT_CLASSES),
        "volatile_timestamp_keys": list(VOLATILE_TIMESTAMP_KEYS),
        "license": dict(license_info or {
            "code": "MIT", "data": "CC-BY-4.0", "public_benchmark_data": False,
        }),
        "files_covered": len(out_entries),
        "entries": out_entries,
    }
    return validate_manifest(payload)


def write_bundle_manifest(path: Any, manifest: Mapping[str, Any]) -> Path:
    """Write a validated manifest to a guarded output path (deterministic text)."""
    validate_manifest(manifest)
    target = guard_output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(manifest), indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    return target


def load_bundle_manifest(path: Any) -> Dict[str, Any]:
    """Load + validate a manifest JSON file."""
    p = Path(path)
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"cannot read manifest {p}: {exc}") from exc
    return validate_manifest(payload)


def regenerate_artifact(entry: Mapping[str, Any], out_dir: Any) -> Path:
    """Deterministically regenerate one ``deterministic_regenerable`` entry."""
    spec = entry.get("regenerate")
    if not isinstance(spec, Mapping):
        raise ManifestError(f"{entry.get('path')}: no regenerate spec")
    rel = _manifest_entry_path(entry.get("path"))
    target = Path(out_dir) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    kind = spec.get("kind")
    if kind == "canonical_instance":
        inst = _core().generate_instance(int(spec["n"]), int(spec["seed"]))
        inst["provenance"]["exported_by"] = INSTANCE_PROVENANCE_EXPORTED_BY
        with open(target, "w", encoding="utf-8", newline="\r\n") as fh:
            json.dump(inst, fh, indent=1)
    elif kind == "core_suite":
        payload = core_suite()
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    else:
        raise ManifestError(f"unknown regenerate kind: {kind!r}")
    return target


def regenerate_to_bytes(entry: Mapping[str, Any]) -> bytes:
    """Regenerate an artifact into a private temp dir and return its bytes."""
    with tempfile.TemporaryDirectory(prefix="cfldp_regenerate_") as tmp:
        target = regenerate_artifact(entry, tmp)
        return target.read_bytes()


def emit_core_bundle(out_dir: Any, *, records: Optional[Sequence[Mapping[str, Any]]] = None,
                     run_suite: bool = False, only: Optional[Iterable[str]] = None,
                     bundle_id: str = CORE_BUNDLE_ID,
                     generated_at_utc: Optional[str] = None) -> Dict[str, Any]:
    """Emit the core benchmark bundle (instances + suite + records) + manifest.

    Emit into a fresh/empty directory: coverage is 100% of emitted files, so
    pre-existing unlisted files make the manifest build fail loudly.
    """
    out = guard_output_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    for (name, n, seed, _digest) in CANONICAL_INSTANCE_FILES:
        rel = f"instances/{name}"
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        inst = _core().generate_instance(n, seed)
        inst["provenance"]["exported_by"] = INSTANCE_PROVENANCE_EXPORTED_BY
        with open(target, "w", encoding="utf-8", newline="\r\n") as fh:
            json.dump(inst, fh, indent=1)
        entries.append({
            "path": rel, "artifact_class": ARTIFACT_CLASS_DETERMINISTIC,
            "schema": "cfldp.instance.v1",
            "regenerate": {"kind": "canonical_instance", "n": n, "seed": seed},
        })
    suite_rel = "cfldp-bench-core.json"
    suite_path = out / suite_rel
    suite_path.write_text(
        json.dumps(core_suite(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    entries.append({
        "path": suite_rel, "artifact_class": ARTIFACT_CLASS_DETERMINISTIC,
        "schema": SUITE_SCHEMA, "regenerate": {"kind": "core_suite"},
    })
    recs: List[Dict[str, Any]] = [dict(r) for r in (records or [])]
    if run_suite:
        recs.extend(benchmark_records_from_suite_result(run_core_suite(only=only)))
    for rec in recs:
        validate_benchmark_record(rec)
        rel = f"records/{rec['record_id']}.json"
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        entries.append({
            "path": rel, "artifact_class": ARTIFACT_CLASS_OBSERVATION,
            "schema": BENCHMARK_RESULT_SCHEMA, "regenerate": None,
        })
    manifest = build_bundle_manifest(out, entries, bundle_id=bundle_id,
                                     generated_at_utc=generated_at_utc)
    write_bundle_manifest(out / MANIFEST_FILENAME, manifest)
    return manifest


def verify_bundle(bundle_dir: Any, *, manifest_name: str = MANIFEST_FILENAME) -> Dict[str, Any]:
    """Class-split ``--check``: verify a bundle against its manifest.

    * ``deterministic_regenerable`` entries are regenerated into a temp dir
      and byte-compared ignoring only :data:`VOLATILE_TIMESTAMP_KEYS`; any
      other 1-byte difference (or a hash mismatch) fails.
    * ``recorded_observation`` entries are NEVER regenerated for equality:
      manifest SHA-256/bytes and (when declared) the record schema +
      ``content_sha256`` are verified; tamper fails.
    * The manifest must cover 100% of emitted files (uncovered/missing fail).
    Returns a report dict (``ok`` true iff no failures); never raises on
    tampered input.
    """
    base = Path(bundle_dir)
    report: Dict[str, Any] = {
        "schema": BUNDLE_CHECK_SCHEMA,
        "bundle_dir": str(base),
        "manifest": manifest_name,
        "ok": False,
        "manifest_schema": None,
        "manifest_sha256": None,
        "files_covered": 0,
        "emitted_files": 0,
        "entries_checked": 0,
        "deterministic_checked": 0,
        "observation_checked": 0,
        "classes": {c: 0 for c in ARTIFACT_CLASSES},
        "regenerated": [],
        "observation_regenerated": [],
        "failures": [],
    }
    failures: List[Dict[str, Any]] = report["failures"]
    manifest_path = base / manifest_name
    if not base.is_dir():
        failures.append({"path": str(base), "reason": "bundle_dir_missing"})
        return report
    if not manifest_path.is_file():
        failures.append({"path": manifest_name, "reason": "manifest_missing"})
        return report
    report["manifest_sha256"] = sha256_file(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_manifest(manifest)
    except Exception as exc:
        failures.append({"path": manifest_name, "reason": "manifest_invalid",
                         "detail": str(exc)})
        return report
    report["manifest_schema"] = manifest.get("schema")
    entries = list(manifest.get("entries", []))
    report["files_covered"] = len(entries)
    report["entries_checked"] = len(entries)
    listed = set()
    for entry in entries:
        rel = entry["path"]
        listed.add(rel)
        cls = entry["artifact_class"]
        report["classes"][cls] = report["classes"].get(cls, 0) + 1
        target = base / rel
        if not target.is_file():
            failures.append({"path": rel, "artifact_class": cls, "reason": "missing_file"})
            continue
        data = target.read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        if len(data) != int(entry["bytes"]):
            failures.append({"path": rel, "artifact_class": cls, "reason": "bytes_mismatch",
                             "expected": int(entry["bytes"]), "actual": len(data)})
        if actual_sha != entry["sha256"]:
            failures.append({"path": rel, "artifact_class": cls, "reason": "sha256_mismatch",
                             "expected": entry["sha256"], "actual": actual_sha})
        if cls == ARTIFACT_CLASS_DETERMINISTIC:
            report["deterministic_checked"] += 1
            try:
                regen = regenerate_to_bytes(entry)
            except Exception as exc:
                failures.append({"path": rel, "artifact_class": cls,
                                 "reason": "regenerate_error", "detail": str(exc)})
                continue
            report["regenerated"].append(rel)
            if not bytes_equal_ignoring_volatile_timestamps(data, regen):
                failures.append({
                    "path": rel, "artifact_class": cls,
                    "reason": "regenerate_mismatch",
                    "first_diff_byte": first_differing_byte(
                        mask_volatile_timestamps(data), mask_volatile_timestamps(regen)),
                })
        else:
            report["observation_checked"] += 1
            # NEVER regenerated for equality: hash + schema only.
            if entry.get("schema") == BENCHMARK_RESULT_SCHEMA:
                try:
                    parsed = json.loads(data.decode("utf-8"))
                    validate_benchmark_record(parsed)
                except Exception as exc:
                    failures.append({"path": rel, "artifact_class": cls,
                                     "reason": "observation_schema_invalid",
                                     "detail": str(exc)})
    emitted = _bundle_files(base, manifest_name)
    report["emitted_files"] = len(emitted)
    emitted_set = set(emitted)
    for rel in emitted:
        if rel not in listed:
            failures.append({"path": rel, "reason": "uncovered_file"})
    for rel in sorted(listed - emitted_set):
        # already reported as missing_file above; keep a distinct marker
        if not any(f.get("path") == rel and f.get("reason") == "missing_file"
                   for f in failures):
            failures.append({"path": rel, "reason": "missing_file"})
    report["ok"] = not failures
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_suite_summary(result: Mapping[str, Any]) -> None:
    print(f"suite={result['suite_ref']} sha256={result['suite_sha256']}")
    print(f"python={result['python_version']} core_sha256={result['core_sha256']}")
    for case in result["cases"]:
        for arm in case["arms"]:
            obj = arm.get("objective")
            obj_s = "None" if obj is None else f"{obj:.12f}"
            extra = ""
            if arm["kind"] == "tla":
                extra = (f" true={arm.get('true_objective'):.12f}"
                         f" segs={arm.get('total_segments')}" if arm.get("true_objective") is not None else "")
            print(f"{case['case_id']} [{arm['kind']}] status={arm.get('status')} "
                  f"certified={arm.get('certified')} objective={obj_s}{extra} "
                  f"configurations={case['configurations']} elapsed_ms={arm.get('elapsed_ms')}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="core.pipeline", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("suite", help="run the core benchmark suite")
    ps.add_argument("--json", dest="json_path", default=None)
    ps.add_argument("--only", default=None, help="comma-separated case ids")
    ps.add_argument("--exact-time-limit", type=float, default=None)
    ps.add_argument("--tla-time-limit", type=float, default=None)

    ph = sub.add_parser("hashes", help="print protected + bundled instance hashes")
    ph.add_argument("--json", dest="json_path", default=None)

    pg = sub.add_parser("guard", help="check whether a path is writable (exit 0) or protected (exit 3)")
    pg.add_argument("path")

    pm = sub.add_parser("manifest",
                        help="emit a core benchmark bundle + cfldp.bundle_manifest.v1")
    pm.add_argument("--out", required=True, help="bundle directory (use a fresh/empty dir)")
    pm.add_argument("--only", default=None, help="comma-separated suite case ids for records")
    pm.add_argument("--no-run", action="store_true",
                    help="emit deterministic files only (do not run the suite / records)")
    pm.add_argument("--records", default=None,
                    help="JSON file with a list of cfldp.benchmark_result.v1 records to include")
    pm.add_argument("--check", action="store_true",
                    help="run the class-split verifier after emitting (deterministic regenerate + observation hash/schema)")
    pm.add_argument("--json", dest="json_path", default=None)

    pc = sub.add_parser("check",
                        help="verify a bundle against its manifest (deterministic regenerate vs observation hash/schema)")
    pc.add_argument("--bundle", required=True)
    pc.add_argument("--json", dest="json_path", default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "suite":
        only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
        result = run_core_suite(only=only, exact_time_limit_s=args.exact_time_limit,
                                tla_time_limit_s=args.tla_time_limit)
        _print_suite_summary(result)
        if args.json_path:
            target = guard_output_path(args.json_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"JSON written to {target}")
        return 0
    if args.command == "hashes":
        payload = guard_snapshot()
        payload["python_version"] = platform.python_version()
        print(json.dumps(payload, indent=2))
        if args.json_path:
            target = guard_output_path(args.json_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.command == "guard":
        try:
            rp = guard_output_path(args.path)
        except ProtectedPathError as exc:
            print(f"PROTECTED: {exc}")
            return 3
        print(f"ALLOWED: {rp}")
        return 0
    if args.command == "manifest":
        try:
            records = None
            if args.records:
                raw = json.loads(Path(args.records).read_text(encoding="utf-8"))
                records = raw if isinstance(raw, list) else [raw]
            only = ([s.strip() for s in args.only.split(",") if s.strip()]
                    if args.only else None)
            manifest = emit_core_bundle(args.out, records=records,
                                        run_suite=not args.no_run, only=only)
            print(f"manifest={MANIFEST_SCHEMA} bundle={manifest['bundle_id']} "
                  f"entries={manifest['files_covered']} out={args.out}")
            for e in manifest["entries"]:
                print(f"  {e['artifact_class']} {e['path']} bytes={e['bytes']} sha256={e['sha256']}")
            if args.json_path:
                target = guard_output_path(args.json_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        except (ManifestError, BenchmarkRecordError, CapIsolationError,
                SuiteValidationError, ProtectedPathError, ValueError, OSError) as exc:
            print(f"ERROR: {exc}")
            return 2
        if not args.check:
            return 0
        report = verify_bundle(args.out)
        print(json.dumps(report, indent=2))
        return 0 if report.get("ok") else 1
    if args.command == "check":
        report = verify_bundle(args.bundle)
        print(json.dumps(report, indent=2))
        if args.json_path:
            target = guard_output_path(args.json_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0 if report.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
