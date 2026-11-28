"""Pure-Python spatial cross-matching algorithms for astronomical catalogs.

Given a query catalog A (size N) and a reference catalog B (size M), each
algorithm finds for every source a in A its nearest angular neighbor b in B
within a tolerance radius r (in arcseconds), using only Python's standard library.

Algorithms implemented:
1. brute_force_match       - Theta(N * M) exact nested-loop baseline
2. plane_sweep_match       - O(M log M + N (log M + k_strip)) Dec-sorted binary search
3. kdtree_match            - O(M log M) build, O(N log M) avg query 3D unit-sphere KD-Tree
4. spatial_hash_grid_match - O(M) build, O(N) expected query 2D hash grid (3x3 exact)
5. healpix_hash_join_match - O(M + N) approximate hash join on NOIRLab's nest4096 index

Every function returns a MatchResult containing:
- matches: dict mapping query source_id -> (ref source_id, separation_arcsec)
- build_time_s: index construction wall-clock time
- query_time_s: query execution wall-clock time
- distance_evals: exact count of pairwise distance evaluations (elementary ops)
- peak_memory_kb: peak memory delta measured via tracemalloc (when enabled)
"""

from __future__ import annotations

import bisect
import math
import time
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from catalog_io import (
    ARCSEC_PER_DEG,
    DEG_TO_RAD,
    Source,
    arcsec_to_chord_sq,
    chord_sq_to_arcsec,
)


@dataclass
class MatchResult:
    """Output and instrumentation metrics for a catalog cross-match run."""

    algorithm: str
    n_query: int
    n_ref: int
    radius_arcsec: float
    matches: dict[int, tuple[int, float]]
    build_time_s: float
    query_time_s: float
    distance_evals: int
    peak_memory_kb: float

    @property
    def total_time_s(self) -> float:
        return self.build_time_s + self.query_time_s

    @property
    def match_count(self) -> int:
        return len(self.matches)


def _run_with_memory_tracking(
    track_memory: bool, fn: Callable[[], tuple[dict[int, tuple[int, float]], float, float, int]]
) -> tuple[dict[int, tuple[int, float]], float, float, int, float]:
    """Execute algorithm function while optionally recording peak memory."""
    if not track_memory:
        matches, build_s, query_s, evals = fn()
        return matches, build_s, query_s, evals, 0.0

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base_cur, _ = tracemalloc.get_traced_memory()
    matches, build_s, query_s, evals = fn()
    _, peak = tracemalloc.get_traced_memory()
    if not already_tracing:
        tracemalloc.stop()
    peak_kb = max(0.0, (peak - base_cur) / 1024.0)
    return matches, build_s, query_s, evals, peak_kb


# ---------------------------------------------------------------------------
# 1. Brute-Force Linear Scan — Theta(N * M)
# ---------------------------------------------------------------------------

def brute_force_match(
    query: list[Source],
    ref: list[Source],
    radius_arcsec: float,
    track_memory: bool = False,
) -> MatchResult:
    """Exact nearest-neighbor cross-match via exhaustive pairwise scan."""
    r2 = arcsec_to_chord_sq(radius_arcsec)

    def _run() -> tuple[dict[int, tuple[int, float]], float, float, int]:
        t0 = time.perf_counter()
        ref_pts = [(s.x, s.y, s.z, s.source_id) for s in ref]
        t1 = time.perf_counter()

        matches: dict[int, tuple[int, float]] = {}
        evals = 0
        for q in query:
            qx, qy, qz = q.x, q.y, q.z
            best_d2 = r2
            best_id = -1
            for rx, ry, rz, rid in ref_pts:
                dx = qx - rx
                dy = qy - ry
                dz = qz - rz
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d2 or (d2 == best_d2 and (best_id == -1 or rid < best_id)):
                    best_d2 = d2
                    best_id = rid
            evals += len(ref_pts)
            if best_id != -1:
                matches[q.source_id] = (best_id, chord_sq_to_arcsec(best_d2))
        t2 = time.perf_counter()
        return matches, t1 - t0, t2 - t1, evals

    matches, build_s, query_s, evals, peak_kb = _run_with_memory_tracking(track_memory, _run)
    return MatchResult(
        algorithm="Brute Force",
        n_query=len(query),
        n_ref=len(ref),
        radius_arcsec=radius_arcsec,
        matches=matches,
        build_time_s=build_s,
        query_time_s=query_s,
        distance_evals=evals,
        peak_memory_kb=peak_kb,
    )


# ---------------------------------------------------------------------------
# 2. Sort + Binary Search (Declination Plane-Sweep) — O(M log M + N(log M + k))
# ---------------------------------------------------------------------------

def plane_sweep_match(
    query: list[Source],
    ref: list[Source],
    radius_arcsec: float,
    track_memory: bool = False,
) -> MatchResult:
    """Exact cross-match by sorting ref on Declination and binary-searching strips.

    For each query at (ra, dec), only reference sources with
        dec - r <= ref.dec <= dec + r
    can be within angular radius r. Within that strip, we also apply a cheap
    Right Ascension bounding check |delta_ra| <= r / cos(dec_max) before
    computing the exact 3D chord distance.
    """
    r_deg = radius_arcsec / ARCSEC_PER_DEG
    r2 = arcsec_to_chord_sq(radius_arcsec)
    sin_half_r = math.sin(r_deg * DEG_TO_RAD * 0.5)

    def _run() -> tuple[dict[int, tuple[int, float]], float, float, int]:
        t0 = time.perf_counter()
        sorted_ref = sorted(ref, key=lambda s: s.dec)
        ref_decs = [s.dec for s in sorted_ref]
        ref_data = [(s.ra, s.x, s.y, s.z, s.source_id) for s in sorted_ref]
        t1 = time.perf_counter()

        matches: dict[int, tuple[int, float]] = {}
        evals = 0
        # Slight epsilon on declination window guards against floating-point edge rounding
        dec_margin = r_deg + 1e-12
        for q in query:
            qdec = q.dec
            lo = bisect.bisect_left(ref_decs, qdec - dec_margin)
            hi = bisect.bisect_right(ref_decs, qdec + dec_margin)
            if lo >= hi:
                continue

            qra, qx, qy, qz = q.ra, q.x, q.y, q.z
            # Exact conservative RA half-width across [qdec - r, qdec + r]
            max_abs_dec = min(89.999, max(abs(qdec - r_deg), abs(qdec + r_deg)))
            cos_max = math.cos(max_abs_dec * DEG_TO_RAD)
            ratio = min(1.0, sin_half_r / cos_max)
            ra_margin = (2.0 * math.asin(ratio) / DEG_TO_RAD) + 1e-12

            best_d2 = r2
            best_id = -1
            for i in range(lo, hi):
                rra, rx, ry, rz, rid = ref_data[i]
                dra = abs(qra - rra)
                if dra > 180.0:
                    dra = 360.0 - dra
                if dra > ra_margin:
                    continue
                evals += 1
                dx = qx - rx
                dy = qy - ry
                dz = qz - rz
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d2 or (d2 == best_d2 and (best_id == -1 or rid < best_id)):
                    best_d2 = d2
                    best_id = rid
            if best_id != -1:
                matches[q.source_id] = (best_id, chord_sq_to_arcsec(best_d2))
        t2 = time.perf_counter()
        return matches, t1 - t0, t2 - t1, evals

    matches, build_s, query_s, evals, peak_kb = _run_with_memory_tracking(track_memory, _run)
    return MatchResult(
        algorithm="Plane Sweep (Dec Sort + Bisect)",
        n_query=len(query),
        n_ref=len(ref),
        radius_arcsec=radius_arcsec,
        matches=matches,
        build_time_s=build_s,
        query_time_s=query_s,
        distance_evals=evals,
        peak_memory_kb=peak_kb,
    )


# ---------------------------------------------------------------------------
# 3. 3D Unit-Sphere KD-Tree — O(M log M) build, O(N log M) avg query
# ---------------------------------------------------------------------------

def _build_kdtree(
    pts: list[tuple[float, float, float, int]],
    depth: int = 0,
    leaf_size: int = 16,
) -> Any:
    """Recursively construct a balanced 3D KD-Tree with compact tuple nodes.

    Leaf node:     (True, points_list)
    Internal node: (False, axis, split_val, left_child, right_child)
    """
    n = len(pts)
    if n <= leaf_size:
        return (True, pts)

    # Split along the axis with the largest spread (variance/range heuristic
    # prevents degenerate elongated cells on a small patch of the unit sphere).
    min0 = max0 = pts[0][0]
    min1 = max1 = pts[0][1]
    min2 = max2 = pts[0][2]
    for p in pts:
        v0, v1, v2 = p[0], p[1], p[2]
        if v0 < min0:
            min0 = v0
        elif v0 > max0:
            max0 = v0
        if v1 < min1:
            min1 = v1
        elif v1 > max1:
            max1 = v1
        if v2 < min2:
            min2 = v2
        elif v2 > max2:
            max2 = v2

    s0 = max0 - min0
    s1 = max1 - min1
    s2 = max2 - min2
    if s0 >= s1 and s0 >= s2:
        axis = 0
    elif s1 >= s2:
        axis = 1
    else:
        axis = 2

    pts.sort(key=lambda p: p[axis])
    mid = n >> 1
    split_val = pts[mid][axis]
    left = _build_kdtree(pts[:mid], depth + 1, leaf_size)
    right = _build_kdtree(pts[mid:], depth + 1, leaf_size)
    return (False, axis, split_val, left, right)


def kdtree_match(
    query: list[Source],
    ref: list[Source],
    radius_arcsec: float,
    leaf_size: int = 16,
    track_memory: bool = False,
) -> MatchResult:
    """Exact cross-match using a 3D unit-sphere KD-Tree with branch-and-bound."""
    r2 = arcsec_to_chord_sq(radius_arcsec)

    def _run() -> tuple[dict[int, tuple[int, float]], float, float, int]:
        t0 = time.perf_counter()
        ref_pts = [(s.x, s.y, s.z, s.source_id) for s in ref]
        root = _build_kdtree(ref_pts, 0, leaf_size) if ref_pts else None
        t1 = time.perf_counter()

        matches: dict[int, tuple[int, float]] = {}
        evals = 0
        if root is None:
            return matches, t1 - t0, 0.0, 0

        # Iterative explicit stack with dynamic branch-and-bound pruning:
        # each entry is (node, min_possible_dist_sq). Before descending into a
        # pushed far subtree, we re-check min_possible_dist_sq against the
        # tightened best_d2 found in the near subtree.
        stack: list[tuple[Any, float]] = []
        for q in query:
            qx, qy, qz = q.x, q.y, q.z
            qcoords = (qx, qy, qz)
            best_d2 = r2
            best_id = -1

            stack.append((root, 0.0))
            while stack:
                node, min_d2 = stack.pop()
                if min_d2 > best_d2:
                    continue
                if node[0]:  # Leaf node
                    for rx, ry, rz, rid in node[1]:
                        evals += 1
                        dx = qx - rx
                        dy = qy - ry
                        dz = qz - rz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best_d2 or (d2 == best_d2 and (best_id == -1 or rid < best_id)):
                            best_d2 = d2
                            best_id = rid
                else:
                    axis = node[1]
                    diff = qcoords[axis] - node[2]
                    diff2 = diff * diff
                    # Visit the nearer child first so best_d2 shrinks early,
                    # maximizing dynamic pruning of the farther subtree.
                    if diff <= 0.0:
                        near_child = node[3]
                        far_child = node[4]
                    else:
                        near_child = node[4]
                        far_child = node[3]
                    if diff2 <= best_d2:
                        stack.append((far_child, diff2))
                    stack.append((near_child, 0.0))

            if best_id != -1:
                matches[q.source_id] = (best_id, chord_sq_to_arcsec(best_d2))
        t2 = time.perf_counter()
        return matches, t1 - t0, t2 - t1, evals

    matches, build_s, query_s, evals, peak_kb = _run_with_memory_tracking(track_memory, _run)
    return MatchResult(
        algorithm="3D KD-Tree",
        n_query=len(query),
        n_ref=len(ref),
        radius_arcsec=radius_arcsec,
        matches=matches,
        build_time_s=build_s,
        query_time_s=query_s,
        distance_evals=evals,
        peak_memory_kb=peak_kb,
    )


# ---------------------------------------------------------------------------
# 4. Uniform Spatial Hash Grid (3x3 Neighborhood) — O(M) build, O(N) expected query
# ---------------------------------------------------------------------------

def spatial_hash_grid_match(
    query: list[Source],
    ref: list[Source],
    radius_arcsec: float,
    track_memory: bool = False,
) -> MatchResult:
    """Exact cross-match using a 2D sky-coordinate spatial hash grid.

    Cell height is set to d_dec = r_deg and cell width to
        d_ra = 2 * arcsin(sin(r/2) / cos(dec_max))
    where dec_max is the maximum |dec| across both catalogs (plus r).
    This strictly guarantees that any reference source within angular radius r
    of a query source resides in the query's cell or one of its 8 neighbors.
    """
    r_deg = radius_arcsec / ARCSEC_PER_DEG
    r2 = arcsec_to_chord_sq(radius_arcsec)

    def _run() -> tuple[dict[int, tuple[int, float]], float, float, int]:
        t0 = time.perf_counter()
        if not ref or not query:
            return {}, 0.0, 0.0, 0

        max_abs_dec = max(
            max(abs(s.dec) for s in ref),
            max(abs(s.dec) for s in query),
        ) + r_deg
        max_abs_dec = min(89.999, max_abs_dec)
        sin_half_r = math.sin(r_deg * DEG_TO_RAD * 0.5)
        cos_max = math.cos(max_abs_dec * DEG_TO_RAD)
        d_dec = r_deg + 1e-12
        d_ra = (2.0 * math.asin(min(1.0, sin_half_r / cos_max)) / DEG_TO_RAD) + 1e-12
        inv_d_ra = 1.0 / d_ra
        inv_d_dec = 1.0 / d_dec

        grid: dict[tuple[int, int], list[tuple[float, float, float, int]]] = defaultdict(list)
        for s in ref:
            gx = math.floor(s.ra * inv_d_ra)
            gy = math.floor(s.dec * inv_d_dec)
            grid[(gx, gy)].append((s.x, s.y, s.z, s.source_id))
        t1 = time.perf_counter()

        matches: dict[int, tuple[int, float]] = {}
        evals = 0
        grid_get = grid.get
        n_ra_bins = math.ceil(360.0 * inv_d_ra)
        near_wrap = any(s.ra < d_ra or s.ra > 360.0 - d_ra for s in query)

        for q in query:
            qx, qy, qz = q.x, q.y, q.z
            gx = math.floor(q.ra * inv_d_ra)
            gy = math.floor(q.dec * inv_d_dec)
            best_d2 = r2
            best_id = -1

            for dx_cell in (-1, 0, 1):
                nx = gx + dx_cell
                if near_wrap:
                    nx %= n_ra_bins
                for dy_cell in (-1, 0, 1):
                    bucket = grid_get((nx, gy + dy_cell))
                    if bucket is None:
                        continue
                    for rx, ry, rz, rid in bucket:
                        evals += 1
                        dx = qx - rx
                        dy = qy - ry
                        dz = qz - rz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best_d2 or (d2 == best_d2 and (best_id == -1 or rid < best_id)):
                            best_d2 = d2
                            best_id = rid

            if best_id != -1:
                matches[q.source_id] = (best_id, chord_sq_to_arcsec(best_d2))
        t2 = time.perf_counter()
        return matches, t1 - t0, t2 - t1, evals

    matches, build_s, query_s, evals, peak_kb = _run_with_memory_tracking(track_memory, _run)
    return MatchResult(
        algorithm="Spatial Hash Grid (3x3)",
        n_query=len(query),
        n_ref=len(ref),
        radius_arcsec=radius_arcsec,
        matches=matches,
        build_time_s=build_s,
        query_time_s=query_s,
        distance_evals=evals,
        peak_memory_kb=peak_kb,
    )


# ---------------------------------------------------------------------------
# 5. Precomputed HEALPix (nest4096) Exact-Key Hash Join — O(M + N) Approx
# ---------------------------------------------------------------------------

def healpix_hash_join_match(
    query: list[Source],
    ref: list[Source],
    radius_arcsec: float,
    track_memory: bool = False,
) -> MatchResult:
    """Approximate cross-match joining on NOIRLab's precomputed nest4096 column.

    Hashes reference sources by their HEALPix NSIDE=4096 pixel ID (~51.5" cells)
    and searches only the query's own pixel. Fast O(M + N), but misses true
    neighbors that straddle a HEALPix pixel boundary (without neighbor pixel
    lookup, which requires HEALPix bit-geometry / healpy).
    """
    r2 = arcsec_to_chord_sq(radius_arcsec)

    def _run() -> tuple[dict[int, tuple[int, float]], float, float, int]:
        t0 = time.perf_counter()
        buckets: dict[int, list[tuple[float, float, float, int]]] = defaultdict(list)
        for s in ref:
            buckets[s.nest4096].append((s.x, s.y, s.z, s.source_id))
        t1 = time.perf_counter()

        matches: dict[int, tuple[int, float]] = {}
        evals = 0
        buckets_get = buckets.get
        for q in query:
            bucket = buckets_get(q.nest4096)
            if bucket is None:
                continue
            qx, qy, qz = q.x, q.y, q.z
            best_d2 = r2
            best_id = -1
            for rx, ry, rz, rid in bucket:
                evals += 1
                dx = qx - rx
                dy = qy - ry
                dz = qz - rz
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d2 or (d2 == best_d2 and (best_id == -1 or rid < best_id)):
                    best_d2 = d2
                    best_id = rid
            if best_id != -1:
                matches[q.source_id] = (best_id, chord_sq_to_arcsec(best_d2))
        t2 = time.perf_counter()
        return matches, t1 - t0, t2 - t1, evals

    matches, build_s, query_s, evals, peak_kb = _run_with_memory_tracking(track_memory, _run)
    return MatchResult(
        algorithm="HEALPix Hash Join (nest4096)",
        n_query=len(query),
        n_ref=len(ref),
        radius_arcsec=radius_arcsec,
        matches=matches,
        build_time_s=build_s,
        query_time_s=query_s,
        distance_evals=evals,
        peak_memory_kb=peak_kb,
    )
