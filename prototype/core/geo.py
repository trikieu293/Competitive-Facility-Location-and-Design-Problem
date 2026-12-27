"""WGS84 geodesy helpers for the real-map workbench (pure standard library).

Geodesy contract:

* Mean Earth radius ``R = 6371.0088`` km.
* Great-circle (Haversine) distance in kilometres, evaluated in the
  ``atan2`` / clamped form so coincident and antipodal points are safe.
* ``q6`` -- exact decimal half-to-even quantiser at 6 decimal places, with
  ``-0`` normalised to ``+0``.  Python and the JS mirror share the same
  shortest-round-trip decimal representation of a binary64 input
  (``Decimal(str(float(value)))`` / ``Decimal(String(value))``).
* Unit-vector conversion for spherical clustering and centroid normalisation.

No I/O, no randomness, no solver imports.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Iterable, Tuple

EARTH_RADIUS_KM = 6371.0088

Q6_DECIMALS = 6
WGS84_LAT_MIN = -90.0
WGS84_LAT_MAX = 90.0
WGS84_LON_MIN = -180.0
WGS84_LON_MAX = 180.0

DISTANCE_UNIT_MIN_KM = 0.01
DISTANCE_UNIT_MAX_KM = 1000.0
DISTANCE_UNIT_DECIMALS = 3
DEFAULT_DISTANCE_UNIT_KM = 1.0

_Q6_QUANT = Decimal("0.000001")
_Q3_QUANT = Decimal("0.001")


def _decimal_of(value: float) -> Decimal:
    """Shortest round-trip decimal of a binary64 value (JS Number parity)."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"expected a real number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {value!r}")
    return Decimal(str(float(value)))


def q6(value: float) -> float:
    """Exact half-to-even quantiser at 6 decimal places; ``-0`` -> ``+0``.

    The quantisation is performed on the shortest decimal representation of the
    binary64 input, so values written with at most 6 decimals are unchanged and
    exact ties round to the even 6th decimal digit.  ``q6`` is idempotent.
    """
    quantised = _decimal_of(value).quantize(_Q6_QUANT, rounding=ROUND_HALF_EVEN)
    out = float(quantised)
    return 0.0 if out == 0.0 else out


def q3(value: float) -> float:
    """Exact half-to-even quantiser at 3 decimal places (``distance_unit_km``)."""
    quantised = _decimal_of(value).quantize(_Q3_QUANT, rounding=ROUND_HALF_EVEN)
    out = float(quantised)
    return 0.0 if out == 0.0 else out


def has_at_most_decimals(value: float, decimals: int) -> bool:
    """True iff the shortest decimal form of ``value`` has <= ``decimals`` dp.

    The check is exact on the shortest round-trip decimal string, so trailing
    zeros do not count (``48.1234560`` and ``48.123456`` are the same binary64
    and both satisfy 6 dp) while ``48.1234567`` does not.
    """
    if decimals < 0:
        raise ValueError("decimals must be >= 0")
    try:
        d = _decimal_of(value)
    except (TypeError, ValueError):
        return False
    quant = Decimal(1).scaleb(-decimals)
    return d == d.quantize(quant)


def coordinate_in_range(latitude: float, longitude: float) -> bool:
    """Finite decimal degrees with latitude [-90, 90] and longitude [-180, 180]."""
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(lat) and math.isfinite(lon)
        and WGS84_LAT_MIN <= lat <= WGS84_LAT_MAX
        and WGS84_LON_MIN <= lon <= WGS84_LON_MAX
    )


def distance_unit_valid(value: float) -> bool:
    """True for a finite ``distance_unit_km`` in [0.01, 1000] with at most 3 dp."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    v = float(value)
    if not math.isfinite(v):
        return False
    if not (DISTANCE_UNIT_MIN_KM <= v <= DISTANCE_UNIT_MAX_KM):
        return False
    return has_at_most_decimals(v, DISTANCE_UNIT_DECIMALS)


# ---------------------------------------------------------------------------
# Great-circle distance
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS84 points (decimal degrees).

    Uses the ``atan2`` / clamped Haversine form with R = 6371.0088 km.  The
    argument order does not matter: the squared half-chord ``a`` is composed
    symmetrically (``sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2``) and
    binary64 multiplication is commutative, so ``d(a, b) == d(b, a)`` exactly.
    Coincident points give ``0.0``; antipodal points give ``pi * R``.
    """
    p1 = math.radians(float(lat1))
    p2 = math.radians(float(lat2))
    dlat = p2 - p1
    dlon = math.radians(float(lon2) - float(lon1))
    sin_dlat = math.sin(dlat / 2.0)
    sin_dlon = math.sin(dlon / 2.0)
    a = sin_dlat * sin_dlat + math.cos(p1) * math.cos(p2) * sin_dlon * sin_dlon
    # Clamp into [0, 1] so rounding above 1 cannot make sqrt(1 - a) NaN.
    if a < 0.0:
        a = 0.0
    elif a > 1.0:
        a = 1.0
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def haversine_pair_km(
    a: Tuple[float, float], b: Tuple[float, float]
) -> float:
    """Haversine for ``(latitude, longitude)`` pairs."""
    return haversine_km(a[0], a[1], b[0], b[1])


# ---------------------------------------------------------------------------
# Unit vectors on the unit sphere
# ---------------------------------------------------------------------------

def unit_vector(latitude: float, longitude: float) -> Tuple[float, float, float]:
    """Unit vector ``(x, y, z)`` for a WGS84 point (decimal degrees).

    ``x = cos(lat) cos(lon)``, ``y = cos(lat) sin(lon)``, ``z = sin(lat)``.
    """
    lat = math.radians(float(latitude))
    lon = math.radians(float(longitude))
    cos_lat = math.cos(lat)
    return (cos_lat * math.cos(lon), cos_lat * math.sin(lon), math.sin(lat))


def latlon_from_unit_vector(vec: Iterable[float]) -> Tuple[float, float]:
    """Inverse of :func:`unit_vector` (no rounding); raises on the zero vector."""
    x, y, z = (float(v) for v in vec)
    hyp = math.hypot(x, y)
    n = math.hypot(hyp, z)
    if n == 0.0 or not math.isfinite(n):
        raise ValueError("unit vector has zero or non-finite norm")
    lat = math.degrees(math.atan2(z, hyp))
    lon = math.degrees(math.atan2(y, x))
    return (lat, lon)


def vector_norm(vec: Iterable[float]) -> float:
    x, y, z = (float(v) for v in vec)
    return math.sqrt(x * x + y * y + z * z)


def scaled_chord_sq(ax: float, ay: float, az: float,
                    bx: float, by: float, bz: float) -> float:
    """Squared Euclidean (chord) distance between two unit vectors."""
    dx = ax - bx
    dy = ay - by
    dz = az - bz
    return dx * dx + dy * dy + dz * dz


__all__ = [
    "EARTH_RADIUS_KM", "Q6_DECIMALS",
    "WGS84_LAT_MIN", "WGS84_LAT_MAX", "WGS84_LON_MIN", "WGS84_LON_MAX",
    "DISTANCE_UNIT_MIN_KM", "DISTANCE_UNIT_MAX_KM", "DISTANCE_UNIT_DECIMALS",
    "DEFAULT_DISTANCE_UNIT_KM",
    "q6", "q3", "has_at_most_decimals", "coordinate_in_range",
    "distance_unit_valid", "haversine_km", "haversine_pair_km",
    "unit_vector", "latlon_from_unit_vector", "vector_norm", "scaled_chord_sq",
]
