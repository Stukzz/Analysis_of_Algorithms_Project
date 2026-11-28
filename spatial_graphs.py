"""Pure-Python computational geometry & spatial graph algorithms for Perseus.

Implements exact Euclidean spatial graph algorithms over tangent-plane projected
J2000 sky coordinates using ONLY Python's standard library:

  1. Tangent-plane (gnomonic) projection: (RA, Dec) -> local Cartesian (x, y) [arcsec]
  2. Delaunay Triangulation — O(N log N) expected via spatially-sorted
     adjacency-walk Bowyer-Watson with star-cavity robustness guard
  3. Exact Voronoi Tessellation — O(N) dual extraction from Delaunay circumcenters,
     Sutherland-Hodgman bounding-box clipping, and Shoelace area / local density
  4. Euclidean Minimum Spanning Tree (EMST) — 3 algorithms compared:
     a) Naive Prim's (implicit complete graph)     — Theta(N^2) time, O(N) space
     b) Naive Kruskal's (explicit complete graph)  — Theta(N^2 log N) time, O(N^2) space
     c) Delaunay + Kruskal's (Union-Find)          — O(N log N) time, O(N) space
  5. MST Filament & Group Extraction — edge-length pruning (Barrow et al. 1985)
"""

from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Callable

from catalog_io import DEG_TO_RAD, RAD_TO_ARCSEC, Source


# ---------------------------------------------------------------------------
# 1. Gnomonic Tangent-Plane Projection & Point Preparation
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Point2D:
    """Projected 2D sky source in tangent-plane arcseconds."""

    idx: int
    source_id: int
    x: float           # East-West tangent offset [arcsec] (+x = East / higher RA)
    y: float           # North-South tangent offset [arcsec] (+y = North / higher Dec)
    ra: float          # Original RA [deg]
    dec: float         # Original Dec [deg]
    mag: float         # Magnitude
    class_star: float  # Star/galaxy classifier


def project_gnomonic(
    sources: list[Source],
    dedup_eps_arcsec: float = 1e-4,
) -> tuple[list[Point2D], tuple[float, float], tuple[float, float, float, float]]:
    """Project (RA, Dec) onto a gnomonic tangent plane centered at the field midpoint.

    Returns:
      - points: deduplicated list of Point2D in arcseconds
      - center: (ra0_deg, dec0_deg)
      - bounds: (x_min, x_max, y_min, y_max)
    """
    if not sources:
        return [], (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)

    ra_min = min(s.ra for s in sources)
    ra_max = max(s.ra for s in sources)
    dec_min = min(s.dec for s in sources)
    dec_max = max(s.dec for s in sources)
    ra0 = 0.5 * (ra_min + ra_max)
    dec0 = 0.5 * (dec_min + dec_max)

    ra0_r = ra0 * DEG_TO_RAD
    dec0_r = dec0 * DEG_TO_RAD
    sin_d0 = math.sin(dec0_r)
    cos_d0 = math.cos(dec0_r)

    # Deduplicate exact/near-coincident positions using a fine hash grid
    inv_eps = 1.0 / dedup_eps_arcsec
    seen: set[tuple[int, int]] = set()
    pts: list[Point2D] = []

    for s in sources:
        ra_r = s.ra * DEG_TO_RAD
        dec_r = s.dec * DEG_TO_RAD
        sin_d = math.sin(dec_r)
        cos_d = math.cos(dec_r)
        dra = ra_r - ra0_r
        cos_dra = math.cos(dra)
        cos_c = sin_d0 * sin_d + cos_d0 * cos_d * cos_dra
        x = (cos_d * math.sin(dra) / cos_c) * RAD_TO_ARCSEC
        y = ((cos_d0 * sin_d - sin_d0 * cos_d * cos_dra) / cos_c) * RAD_TO_ARCSEC

        key = (round(x * inv_eps), round(y * inv_eps))
        if key in seen:
            continue
        seen.add(key)
        pts.append(
            Point2D(
                idx=len(pts),
                source_id=s.source_id,
                x=x,
                y=y,
                ra=s.ra,
                dec=s.dec,
                mag=s.mag,
                class_star=s.class_star,
            )
        )

    x_min = min(p.x for p in pts)
    x_max = max(p.x for p in pts)
    y_min = min(p.y for p in pts)
    y_max = max(p.y for p in pts)
    return pts, (ra0, dec0), (x_min, x_max, y_min, y_max)


# ---------------------------------------------------------------------------
# 2. Disjoint Set Union (Union-Find with Path Compression & Union by Rank)
# ---------------------------------------------------------------------------

class DisjointSet:
    """Standard Union-Find achieving O(alpha(N)) amortized find/union."""

    __slots__ = ("parent", "rank", "components")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        rank = self.rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        self.components -= 1
        return True


# ---------------------------------------------------------------------------
# 3. O(N log N) Delaunay Triangulation (Spatially-Sorted Walk Bowyer-Watson)
# ---------------------------------------------------------------------------

@dataclass
class DelaunayResult:
    """Delaunay triangulation over N 2D sites (plus 3 super-triangle vertices)."""

    n_sites: int
    xs: list[float]                     # length N + 3 (last 3 are super-triangle)
    ys: list[float]                     # length N + 3
    all_triangles: list[tuple[int, int, int]]   # CCW triangles including super-tri
    triangles: list[tuple[int, int, int]]       # CCW triangles among real sites only
    edges: list[tuple[int, int, float]]         # Unique undirected real edges (u, v, dist)
    build_time_s: float
    walk_steps: int
    incircle_tests: int


def _spatial_snake_order(xs: list[float], ys: list[float], n: int) -> list[int]:
    """Order points in a 2D boustrophedon (snake) strip pattern — O(N log N).

    Points inserted in this order are spatially adjacent to the previous point,
    making walking point location in the triangulation expected O(1) hops.
    """
    if n <= 1:
        return list(range(n))
    x_min = min(xs[:n])
    x_max = max(xs[:n])
    y_min = min(ys[:n])
    y_max = max(ys[:n])
    n_bins = max(1, int(math.sqrt(n)))
    inv_dy = n_bins / (y_max - y_min + 1e-9)

    def key_fn(i: int) -> tuple[int, float]:
        row = int((ys[i] - y_min) * inv_dy)
        # Alternate left->right and right->left across rows to eliminate long jumps
        return (row, xs[i] if (row & 1) == 0 else -xs[i])

    order = list(range(n))
    order.sort(key=key_fn)
    return order


def delaunay_triangulate(points: list[Point2D]) -> DelaunayResult:
    """Compute the exact 2D Delaunay triangulation in expected O(N log N) time.

    Uses incremental Bowyer-Watson with:
      - 2D snake spatial sorting for O(1) expected walk-locate steps
      - Triangle-neighbor adjacency array for O(1) cavity BFS
      - Star-cavity expansion guard to guarantee CCW consistency on edge cases
    """
    t0 = time.perf_counter()
    n = len(points)
    if n < 3:
        xs = [p.x for p in points]
        ys = [p.y for p in points]
        edges = []
        if n == 2:
            edges.append((0, 1, math.hypot(xs[0] - xs[1], ys[0] - ys[1])))
        return DelaunayResult(n, xs, ys, [], [], edges, time.perf_counter() - t0, 0, 0)

    xs = [p.x for p in points]
    ys = [p.y for p in points]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 1.0)
    # Huge super-triangle (radius ~ 50 * span) so its vertices sit far at infinity
    r_sup = span * 50.0
    s0, s1, s2 = n, n + 1, n + 2
    xs.extend([cx - 2.0 * r_sup, cx + 2.0 * r_sup, cx])
    ys.extend([cy - r_sup, cy - r_sup, cy + 2.5 * r_sup])

    # Triangle storage:
    #   tri_v[t] = (v0, v1, v2) in counter-clockwise order
    #   tri_n[t] = [n0, n1, n2] where n_k is the triangle opposite vertex v_k
    #              (i.e. across directed edge v_{(k+1)%3} -> v_{(k+2)%3}), or -1
    tri_v: list[tuple[int, int, int]] = [(s0, s1, s2)]
    tri_n: list[list[int]] = [[-1, -1, -1]]
    alive: list[bool] = [True]

    order = _spatial_snake_order(xs, ys, n)
    cur_t = 0
    walk_steps = 0
    incircle_tests = 0
    free_slots: list[int] = []

    for p in order:
        px = xs[p]
        py = ys[p]

        # --- Step A: Walk from last inserted triangle to the triangle containing p ---
        if not alive[cur_t]:
            # Fallback if cur_t was recycled (should not happen)
            for idx_t in range(len(alive) - 1, -1, -1):
                if alive[idx_t]:
                    cur_t = idx_t
                    break

        steps_this = 0
        max_walk = len(tri_v) + 10
        while True:
            a, b, c = tri_v[cur_t]
            ax, ay = xs[a], ys[a]
            bx, by = xs[b], ys[b]
            cx_, cy_ = xs[c], ys[c]
            # Check orientation against each directed CCW edge:
            # edge 0 (opposite a): b -> c
            # edge 1 (opposite b): c -> a
            # edge 2 (opposite c): a -> b
            o0 = (cx_ - bx) * (py - by) - (cy_ - by) * (px - bx)
            if o0 < 0.0:
                nxt = tri_n[cur_t][0]
                if nxt != -1:
                    cur_t = nxt
                    walk_steps += 1
                    steps_this += 1
                    if steps_this < max_walk:
                        continue
            o1 = (ax - cx_) * (py - cy_) - (ay - cy_) * (px - cx_)
            if o1 < 0.0:
                nxt = tri_n[cur_t][1]
                if nxt != -1:
                    cur_t = nxt
                    walk_steps += 1
                    steps_this += 1
                    if steps_this < max_walk:
                        continue
            o2 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            if o2 < 0.0:
                nxt = tri_n[cur_t][2]
                if nxt != -1:
                    cur_t = nxt
                    walk_steps += 1
                    steps_this += 1
                    if steps_this < max_walk:
                        continue
            break

        # --- Step B: BFS across neighbors to find all conflicting (in-circumcircle) triangles ---
        bad: set[int] = {cur_t}
        queue = [cur_t]
        while queue:
            t = queue.pop()
            for nb in tri_n[t]:
                if nb == -1 or nb in bad:
                    continue
                a, b, c = tri_v[nb]
                adx = xs[a] - px
                ady = ys[a] - py
                bdx = xs[b] - px
                bdy = ys[b] - py
                cdx = xs[c] - px
                cdy = ys[c] - py
                incircle_tests += 1
                det = (
                    (adx * adx + ady * ady) * (bdx * cdy - bdy * cdx)
                    - (bdx * bdx + bdy * bdy) * (adx * cdy - ady * cdx)
                    + (cdx * cdx + cdy * cdy) * (adx * bdy - ady * bdx)
                )
                if det > 0.0:
                    bad.add(nb)
                    queue.append(nb)

        # --- Step C: Star-cavity robustness guard ---
        # Ensure every boundary edge (u -> v) sees p strictly to its left (CCW).
        # If floating-point roundoff creates a non-positive triangle (u, v, p),
        # absorb the neighbor across (u -> v) into `bad`.
        changed = True
        while changed:
            changed = False
            for t in list(bad):
                tv = tri_v[t]
                tn = tri_n[t]
                for k in range(3):
                    nb = tn[k]
                    if nb != -1 and nb not in bad:
                        u = tv[(k + 1) % 3]
                        v = tv[(k + 2) % 3]
                        orient = (xs[v] - xs[u]) * (py - ys[u]) - (ys[v] - ys[u]) * (px - xs[u])
                        if orient <= 0.0:
                            bad.add(nb)
                            changed = True

        # --- Step D: Extract ordered boundary polygon of the cavity ---
        # Map each boundary edge u -> (v, outside_neighbor)
        boundary_next: dict[int, tuple[int, int]] = {}
        start_u = -1
        for t in bad:
            tv = tri_v[t]
            tn = tri_n[t]
            for k in range(3):
                nb = tn[k]
                if nb == -1 or nb not in bad:
                    u = tv[(k + 1) % 3]
                    v = tv[(k + 2) % 3]
                    boundary_next[u] = (v, nb)
                    start_u = u
            alive[t] = False
            free_slots.append(t)

        # Walk boundary cycle in CCW order
        poly: list[tuple[int, int, int]] = []
        u = start_u
        for _ in range(len(boundary_next)):
            v, nb = boundary_next[u]
            poly.append((u, v, nb))
            u = v

        # --- Step E: Re-triangulate cavity by connecting p to each boundary edge (u, v) ---
        m = len(poly)
        new_ids: list[int] = []
        for _ in range(m):
            if free_slots:
                tid = free_slots.pop()
                alive[tid] = True
            else:
                tid = len(tri_v)
                tri_v.append((0, 0, 0))
                tri_n.append([-1, -1, -1])
                alive.append(True)
            new_ids.append(tid)

        for i in range(m):
            u, v, nb = poly[i]
            tid = new_ids[i]
            prev_tid = new_ids[i - 1]
            next_tid = new_ids[(i + 1) % m]
            # New triangle is (p, u, v):
            #   opposite p (idx 0) -> edge (u -> v) -> outside neighbor `nb`
            #   opposite u (idx 1) -> edge (v -> p) -> next_tid
            #   opposite v (idx 2) -> edge (p -> u) -> prev_tid
            tri_v[tid] = (p, u, v)
            tri_n[tid] = [nb, next_tid, prev_tid]
            if nb != -1:
                # Update outside neighbor's pointer that used to point into `bad`
                nb_v = tri_v[nb]
                nb_n = tri_n[nb]
                # Neighbor shares edge (v -> u), opposite vertex is the third vertex
                for k in range(3):
                    if nb_v[(k + 1) % 3] == v and nb_v[(k + 2) % 3] == u:
                        nb_n[k] = tid
                        break

        cur_t = new_ids[0]

    # --- Step F: Collect active triangles and unique real Delaunay edges ---
    all_tris: list[tuple[int, int, int]] = []
    real_tris: list[tuple[int, int, int]] = []
    edge_set: set[tuple[int, int]] = set()

    for t in range(len(tri_v)):
        if not alive[t]:
            continue
        a, b, c = tri_v[t]
        all_tris.append((a, b, c))
        if a < n and b < n and c < n:
            real_tris.append((a, b, c))
            for u, v in ((a, b), (b, c), (c, a)):
                if u > v:
                    u, v = v, u
                edge_set.add((u, v))

    edges: list[tuple[int, int, float]] = [
        (u, v, math.hypot(xs[u] - xs[v], ys[u] - ys[v]))
        for u, v in edge_set
    ]
    build_s = time.perf_counter() - t0
    return DelaunayResult(
        n_sites=n,
        xs=xs,
        ys=ys,
        all_triangles=all_tris,
        triangles=real_tris,
        edges=edges,
        build_time_s=build_s,
        walk_steps=walk_steps,
        incircle_tests=incircle_tests,
    )


# ---------------------------------------------------------------------------
# 4. Exact Voronoi Tessellation (Delaunay Dual + Sutherland-Hodgman Clipping)
# ---------------------------------------------------------------------------

@dataclass
class VoronoiResult:
    """Clipped Voronoi tessellation and local environmental densities."""

    cells: list[list[tuple[float, float]]]  # Clipped CCW polygon per site
    areas_arcsec2: list[float]              # Exact cell area [arcsec^2]
    densities_per_arcmin2: list[float]      # Local density = 3600 / area_arcsec2
    build_time_s: float
    total_area_arcsec2: float
    expected_box_area_arcsec2: float


def _circumcenter(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float
) -> tuple[float, float]:
    """Compute circumcenter of triangle (a, b, c) shifted to vertex a for precision."""
    bax = bx - ax
    bay = by - ay
    cax = cx - ax
    cay = cy - ay
    d = 2.0 * (bax * cay - bay * cax)
    if abs(d) < 1e-18:
        return ((ax + bx + cx) / 3.0, (ay + by + cy) / 3.0)
    ba2 = bax * bax + bay * bay
    ca2 = cax * cax + cay * cay
    ux = (cay * ba2 - bay * ca2) / d
    uy = (bax * ca2 - cax * ba2) / d
    return (ax + ux, ay + uy)


def _clip_polygon_to_box(
    poly: list[tuple[float, float]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> list[tuple[float, float]]:
    """Clip a convex polygon against an axis-aligned rectangle (Sutherland-Hodgman)."""
    if not poly:
        return []

    def clip_edge(
        pts: list[tuple[float, float]],
        inside: Callable[[tuple[float, float]], bool],
        intersect: Callable[[tuple[float, float], tuple[float, float]], tuple[float, float]],
    ) -> list[tuple[float, float]]:
        if not pts:
            return []
        out: list[tuple[float, float]] = []
        prev = pts[-1]
        prev_in = inside(prev)
        for curr in pts:
            curr_in = inside(curr)
            if curr_in:
                if not prev_in:
                    out.append(intersect(prev, curr))
                out.append(curr)
            elif prev_in:
                out.append(intersect(prev, curr))
            prev = curr
            prev_in = curr_in
        return out

    # Clip left (x >= x_min)
    pts = clip_edge(
        poly,
        lambda p: p[0] >= x_min,
        lambda a, b: (x_min, a[1] + (b[1] - a[1]) * (x_min - a[0]) / (b[0] - a[0])),
    )
    # Clip right (x <= x_max)
    pts = clip_edge(
        pts,
        lambda p: p[0] <= x_max,
        lambda a, b: (x_max, a[1] + (b[1] - a[1]) * (x_max - a[0]) / (b[0] - a[0])),
    )
    # Clip bottom (y >= y_min)
    pts = clip_edge(
        pts,
        lambda p: p[1] >= y_min,
        lambda a, b: (a[0] + (b[0] - a[0]) * (y_min - a[1]) / (b[1] - a[1]), y_min),
    )
    # Clip top (y <= y_max)
    pts = clip_edge(
        pts,
        lambda p: p[1] <= y_max,
        lambda a, b: (a[0] + (b[0] - a[0]) * (y_max - a[1]) / (b[1] - a[1]), y_max),
    )
    return pts


def _polygon_area(poly: list[tuple[float, float]]) -> float:
    """Exact polygon area via the Shoelace formula."""
    m = len(poly)
    if m < 3:
        return 0.0
    acc = 0.0
    x0, y0 = poly[-1]
    for x1, y1 in poly:
        acc += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return 0.5 * abs(acc)


def build_voronoi_from_delaunay(
    del_res: DelaunayResult,
    bounds: tuple[float, float, float, float],
) -> VoronoiResult:
    """Extract the exact Voronoi tessellation dual from a Delaunay triangulation.

    Using `del_res.all_triangles` (including triangles attached to the far
    super-triangle vertices) automatically closes the infinite Voronoi rays of
    convex-hull sites far outside the survey footprint, so clipping to `bounds`
    yields an exact partition of the bounding rectangle (area conservation = 100%).
    """
    t0 = time.perf_counter()
    n = del_res.n_sites
    xs = del_res.xs
    ys = del_res.ys
    x_min, x_max, y_min, y_max = bounds

    # 1. Compute circumcenters of all active triangles (including super-tri)
    site_tris: list[list[tuple[float, float]]] = [[] for _ in range(n)]
    for a, b, c in del_res.all_triangles:
        cc = _circumcenter(xs[a], ys[a], xs[b], ys[b], xs[c], ys[c])
        if a < n:
            site_tris[a].append(cc)
        if b < n:
            site_tris[b].append(cc)
        if c < n:
            site_tris[c].append(cc)

    # 2. Order each site's Voronoi vertices CCW, clip to survey bounds, compute area
    cells: list[list[tuple[float, float]]] = []
    areas: list[float] = []
    densities: list[float] = []
    total_area = 0.0

    for i in range(n):
        vx, vy = xs[i], ys[i]
        verts = site_tris[i]
        verts.sort(key=lambda c: math.atan2(c[1] - vy, c[0] - vx))
        clipped = _clip_polygon_to_box(verts, x_min, x_max, y_min, y_max)
        area = _polygon_area(clipped)
        cells.append(clipped)
        areas.append(area)
        densities.append(3600.0 / area if area > 0.0 else 0.0)  # sources / arcmin^2
        total_area += area

    expected_area = (x_max - x_min) * (y_max - y_min)
    return VoronoiResult(
        cells=cells,
        areas_arcsec2=areas,
        densities_per_arcmin2=densities,
        build_time_s=time.perf_counter() - t0,
        total_area_arcsec2=total_area,
        expected_box_area_arcsec2=expected_area,
    )


# ---------------------------------------------------------------------------
# 5. Euclidean Minimum Spanning Tree (EMST) — 3 Algorithms Compared
# ---------------------------------------------------------------------------

@dataclass
class MSTResult:
    """Output and instrumentation metrics for an EMST computation."""

    algorithm: str
    n_nodes: int
    edges: list[tuple[int, int, float]]  # (u, v, weight_arcsec), length N - 1
    total_weight_arcsec: float
    prep_time_s: float                   # e.g., Delaunay or edge generation
    mst_time_s: float                    # Prim's or Kruskal's core time
    edges_considered: int
    peak_memory_kb: float

    @property
    def total_time_s(self) -> float:
        return self.prep_time_s + self.mst_time_s


def _with_mem(track_memory: bool, fn: Callable[[], Any]) -> tuple[Any, float]:
    if not track_memory:
        return fn(), 0.0
    already = tracemalloc.is_tracing()
    if not already:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base, _ = tracemalloc.get_traced_memory()
    out = fn()
    _, peak = tracemalloc.get_traced_memory()
    if not already:
        tracemalloc.stop()
    return out, max(0.0, (peak - base) / 1024.0)


def emst_prim_complete(points: list[Point2D], track_memory: bool = False) -> MSTResult:
    """Exact EMST via Naive Prim's algorithm on the implicit complete graph.

    Complexity: Theta(N^2) time, O(N) auxiliary space.
    """
    n = len(points)
    xs = [p.x for p in points]
    ys = [p.y for p in points]

    def _run() -> tuple[list[tuple[int, int, float]], float, float, float, int]:
        t0 = time.perf_counter()
        if n <= 1:
            return [], 0.0, 0.0, 0.0, 0

        in_tree = [False] * n
        min_d2 = [math.inf] * n
        parent = [-1] * n
        min_d2[0] = 0.0
        edges: list[tuple[int, int, float]] = []
        total_w = 0.0
        edges_checked = 0

        for step in range(n):
            # Linear scan for minimum key vertex (optimal for dense complete graph)
            u = -1
            best = math.inf
            for v in range(n):
                if not in_tree[v] and min_d2[v] < best:
                    best = min_d2[v]
                    u = v
            in_tree[u] = True
            if parent[u] != -1:
                w = math.sqrt(best)
                edges.append((parent[u], u, w))
                total_w += w

            ux, uy = xs[u], ys[u]
            for v in range(n):
                if not in_tree[v]:
                    dx = ux - xs[v]
                    dy = uy - ys[v]
                    d2 = dx * dx + dy * dy
                    edges_checked += 1
                    if d2 < min_d2[v]:
                        min_d2[v] = d2
                        parent[v] = u

        t1 = time.perf_counter()
        return edges, total_w, 0.0, t1 - t0, edges_checked

    (edges, total_w, prep_s, mst_s, checked), mem_kb = _with_mem(track_memory, _run)
    return MSTResult(
        algorithm="Naive Prim (Complete Graph)",
        n_nodes=n,
        edges=edges,
        total_weight_arcsec=total_w,
        prep_time_s=prep_s,
        mst_time_s=mst_s,
        edges_considered=checked,
        peak_memory_kb=mem_kb,
    )


def emst_kruskal_complete(points: list[Point2D], track_memory: bool = False) -> MSTResult:
    """Exact EMST via Naive Kruskal's on all N*(N-1)/2 complete-graph edges.

    Complexity: Theta(N^2 log N) time, Theta(N^2) space.
    """
    n = len(points)
    xs = [p.x for p in points]
    ys = [p.y for p in points]

    def _run() -> tuple[list[tuple[int, int, float]], float, float, float, int]:
        t0 = time.perf_counter()
        if n <= 1:
            return [], 0.0, 0.0, 0.0, 0

        all_edges: list[tuple[float, int, int]] = []
        for i in range(n):
            xi, yi = xs[i], ys[i]
            for j in range(i + 1, n):
                dx = xi - xs[j]
                dy = yi - ys[j]
                all_edges.append((dx * dx + dy * dy, i, j))
        t1 = time.perf_counter()

        all_edges.sort()
        dsu = DisjointSet(n)
        mst_edges: list[tuple[int, int, float]] = []
        total_w = 0.0
        for d2, u, v in all_edges:
            if dsu.union(u, v):
                w = math.sqrt(d2)
                mst_edges.append((u, v, w))
                total_w += w
                if len(mst_edges) == n - 1:
                    break
        t2 = time.perf_counter()
        return mst_edges, total_w, t1 - t0, t2 - t1, len(all_edges)

    (edges, total_w, prep_s, mst_s, checked), mem_kb = _with_mem(track_memory, _run)
    return MSTResult(
        algorithm="Naive Kruskal (Complete Graph)",
        n_nodes=n,
        edges=edges,
        total_weight_arcsec=total_w,
        prep_time_s=prep_s,
        mst_time_s=mst_s,
        edges_considered=checked,
        peak_memory_kb=mem_kb,
    )


def emst_delaunay_kruskal(
    points: list[Point2D],
    delaunay_res: DelaunayResult | None = None,
    track_memory: bool = False,
) -> tuple[MSTResult, DelaunayResult]:
    """Exact EMST via Delaunay Triangulation subgraph + Kruskal's (Union-Find).

    Because EMST(P) is guaranteed to be a subgraph of DT(P), and DT(P) has at
    most 3N - 6 edges, this reduces EMST complexity to O(N log N) time and
    O(N) space while simultaneously yielding the Voronoi dual!
    """
    n = len(points)

    def _run() -> tuple[list[tuple[int, int, float]], float, float, float, int, DelaunayResult]:
        d_res = delaunay_res if delaunay_res is not None else delaunay_triangulate(points)
        prep_s = d_res.build_time_s

        t1 = time.perf_counter()
        sorted_edges = sorted(d_res.edges, key=lambda e: e[2])
        dsu = DisjointSet(n)
        mst_edges: list[tuple[int, int, float]] = []
        total_w = 0.0
        for u, v, w in sorted_edges:
            if dsu.union(u, v):
                mst_edges.append((u, v, w))
                total_w += w
                if len(mst_edges) == n - 1:
                    break
        t2 = time.perf_counter()
        return mst_edges, total_w, prep_s, t2 - t1, len(d_res.edges), d_res

    (edges, total_w, prep_s, mst_s, checked, d_res), mem_kb = _with_mem(track_memory, _run)
    res = MSTResult(
        algorithm="Delaunay + Kruskal (EMST)",
        n_nodes=n,
        edges=edges,
        total_weight_arcsec=total_w,
        prep_time_s=prep_s,
        mst_time_s=mst_s,
        edges_considered=checked,
        peak_memory_kb=mem_kb,
    )
    return res, d_res


# ---------------------------------------------------------------------------
# 6. MST Cosmic Filament & Galaxy Subcluster Extraction
# ---------------------------------------------------------------------------

def extract_mst_clusters(
    n_nodes: int,
    mst_edges: list[tuple[int, int, float]],
    length_cutoff_arcsec: float,
    min_group_size: int = 10,
) -> dict[str, Any]:
    """Prune MST edges longer than `length_cutoff_arcsec` to isolate dense groups/filaments.

    In astrophysics (Barrow et al. 1985; Campana et al. 2008), cutting long
    spanning-tree edges separates dense cluster cores and cosmic filaments from
    diffuse field background galaxies.
    """
    dsu = DisjointSet(n_nodes)
    kept_edges: list[tuple[int, int, float]] = []
    degrees = [0] * n_nodes

    for u, v, w in mst_edges:
        if w <= length_cutoff_arcsec:
            dsu.union(u, v)
            kept_edges.append((u, v, w))
            degrees[u] += 1
            degrees[v] += 1

    groups_map: dict[int, list[int]] = {}
    for i in range(n_nodes):
        r = dsu.find(i)
        groups_map.setdefault(r, []).append(i)

    # Sort significant groups by member count descending
    significant = [g for g in groups_map.values() if len(g) >= min_group_size]
    significant.sort(key=len, reverse=True)

    # Topological statistics of the full unpruned MST
    full_deg = [0] * n_nodes
    for u, v, _ in mst_edges:
        full_deg[u] += 1
        full_deg[v] += 1
    leaves = sum(1 for d in full_deg if d == 1)
    chains = sum(1 for d in full_deg if d == 2)
    branches = sum(1 for d in full_deg if d >= 3)

    return {
        "length_cutoff_arcsec": length_cutoff_arcsec,
        "kept_edges": kept_edges,
        "kept_edge_count": len(kept_edges),
        "pruned_edge_count": len(mst_edges) - len(kept_edges),
        "significant_groups": significant,
        "significant_group_count": len(significant),
        "members_in_significant_groups": sum(len(g) for g in significant),
        "largest_group_size": len(significant[0]) if significant else 0,
        "mst_topology": {
            "leaves_deg1": leaves,
            "filament_chains_deg2": chains,
            "branch_nodes_deg3plus": branches,
            "max_degree": max(full_deg) if full_deg else 0,
        },
    }
