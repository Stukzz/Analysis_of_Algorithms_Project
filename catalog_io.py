"""Catalog I/O and spherical geometry utilities using Python's standard library.

Provides exact celestial-sphere coordinate conversions (RA/Dec -> 3D unit vectors),
chord-distance and Haversine angular separation helpers, and streaming CSV loading
for the Euclid ERO Perseus cluster VIS and NISP catalogs.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from typing import Optional

ARCSEC_PER_DEG = 3600.0
DEG_TO_RAD = math.pi / 180.0
RAD_TO_ARCSEC = (180.0 / math.pi) * ARCSEC_PER_DEG


@dataclass(frozen=True, slots=True)
class Source:
    """Compact representation of an astronomical source."""

    source_id: int
    ra: float          # Right Ascension J2000 [deg]
    dec: float         # Declination J2000 [deg]
    x: float           # 3D unit-sphere Cartesian X
    y: float           # 3D unit-sphere Cartesian Y
    z: float           # 3D unit-sphere Cartesian Z
    mag: float         # mag_auto
    mag_err: float     # magerr_auto
    flux: float        # flux_auto
    class_star: float  # SExtractor star/galaxy classifier (0=galaxy, 1=star)
    nest4096: int      # Precomputed HEALPix NEST index (NSIDE=4096)
    htm9: int          # Precomputed HTM level-9 index
    band: str          # 'VIS', 'Y', 'J', or 'H'


def radec_to_unit_xyz(ra_deg: float, dec_deg: float) -> tuple[float, float, float]:
    """Convert spherical (RA, Dec) in degrees to a 3D unit vector (x, y, z)."""
    ra_rad = ra_deg * DEG_TO_RAD
    dec_rad = dec_deg * DEG_TO_RAD
    cos_dec = math.cos(dec_rad)
    return (
        cos_dec * math.cos(ra_rad),
        cos_dec * math.sin(ra_rad),
        math.sin(dec_rad),
    )


def arcsec_to_chord_sq(radius_arcsec: float) -> float:
    """Convert an angular radius in arcseconds to squared 3D chord distance.

    For two unit vectors u, v separated by angle theta:
        ||u - v||^2 = 4 * sin^2(theta / 2)
    Because sin(theta / 2) is strictly monotonic for theta in [0, pi],
    squared chord distance preserves exact nearest-neighbor ordering without
    trigonometric calls inside inner loops.
    """
    half_rad = (radius_arcsec / ARCSEC_PER_DEG) * DEG_TO_RAD * 0.5
    chord = 2.0 * math.sin(half_rad)
    return chord * chord


def chord_sq_to_arcsec(chord_sq: float) -> float:
    """Convert squared 3D unit-sphere chord distance back to arcseconds."""
    if chord_sq <= 0.0:
        return 0.0
    half_chord = math.sqrt(chord_sq) * 0.5
    if half_chord >= 1.0:
        return 180.0 * ARCSEC_PER_DEG
    return 2.0 * math.asin(half_chord) * RAD_TO_ARCSEC


def haversine_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Exact spherical angular separation via the Haversine formula [arcsec]."""
    r1 = ra1 * DEG_TO_RAD
    d1 = dec1 * DEG_TO_RAD
    r2 = ra2 * DEG_TO_RAD
    d2 = dec2 * DEG_TO_RAD
    sin_ddec = math.sin((d2 - d1) * 0.5)
    sin_dra = math.sin((r2 - r1) * 0.5)
    a = sin_ddec * sin_ddec + math.cos(d1) * math.cos(d2) * sin_dra * sin_dra
    return 2.0 * math.asin(min(1.0, math.sqrt(a))) * RAD_TO_ARCSEC


def load_catalog(
    csv_path: str,
    band_filter: Optional[str] = None,
    default_band: str = "VIS",
    limit: Optional[int] = None,
) -> list[Source]:
    """Load a NOIRLab Euclid ERO Perseus CSV catalog into Source records."""
    sources: list[Source] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        has_band = reader.fieldnames is not None and "band" in reader.fieldnames
        for row in reader:
            band = row["band"] if has_band else default_band
            if band_filter is not None and band != band_filter:
                continue
            ra = float(row["alpha_j2000"])
            dec = float(row["delta_j2000"])
            x, y, z = radec_to_unit_xyz(ra, dec)
            sources.append(
                Source(
                    source_id=int(row["number"]),
                    ra=ra,
                    dec=dec,
                    x=x,
                    y=y,
                    z=z,
                    mag=float(row["mag_auto"]),
                    mag_err=float(row["magerr_auto"]),
                    flux=float(row["flux_auto"]),
                    class_star=float(row["class_star"]),
                    nest4096=int(row["nest4096"]),
                    htm9=int(row["htm9"]),
                    band=band,
                )
            )
            if limit is not None and len(sources) >= limit:
                break
    return sources


def sample_catalog(sources: list[Source], n: int, seed: int = 42) -> list[Source]:
    """Return a deterministic uniform random sample of size n without replacement.

    The source CSV files are pre-sorted by magnitude (mag_auto), so uniform
    random sampling ensures consistent spatial density across scaling tests.
    """
    if n >= len(sources):
        return list(sources)
    rng = random.Random(seed)
    return rng.sample(sources, n)
