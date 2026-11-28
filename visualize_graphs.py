"""Pure-Python SVG visualizations for the Perseus Spatial Graph Analysis.

Generates 4 vector figures in `results/` using zero third-party packages:
  1. results/graph_scaling_runtime.svg   - EMST & Voronoi log-log runtime scaling
  2. results/graph_scaling_edges.svg     - Complete graph O(N^2) vs Delaunay O(N) edges
  3. results/perseus_voronoi_density.svg - Exact Voronoi Tessellation colored by local density
  4. results/perseus_mst_filaments.svg   - Euclidean MST filament network & isolated subclusters
"""

from __future__ import annotations

import json
import math
import os
from html import escape
from typing import Any

RESULTS_DIR = "results"
INPUT_JSON = os.path.join(RESULTS_DIR, "graph_benchmark_results.json")

PALETTE = {
    "Naive Kruskal (Complete Graph)": "#dc2626",
    "Naive Prim (Complete Graph)": "#d97706",
    "Delaunay + Kruskal (EMST)": "#2563eb",
    "Voronoi Dual Extraction": "#059669",
    "Full Pipeline (Delaunay + Voronoi + EMST)": "#7c3aed",
}


def svg_header(w: int, h: int, title: str, bg: str = "#ffffff") -> list[str]:
    text_col = "#1e293b" if bg == "#ffffff" else "#f8fafc"
    sub_col = "#475569" if bg == "#ffffff" else "#cbd5e1"
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f"  <title>{escape(title)}</title>",
        "  <style>",
        f"    text {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; fill: {text_col}; }}",
        "    .title { font-size: 18px; font-weight: 700; }",
        f"    .subtitle {{ font-size: 12.5px; fill: {sub_col}; }}",
        f"    .axis-label {{ font-size: 13px; font-weight: 600; fill: {text_col}; }}",
        f"    .tick {{ font-size: 11px; fill: {sub_col}; }}",
        f"    .legend {{ font-size: 11.5px; fill: {text_col}; }}",
        f"    .note {{ font-size: 10.5px; fill: {sub_col}; }}",
        "  </style>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{bg}" rx="8"/>',
    ]


def fmt_pow10(exp: int) -> str:
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"10{str(exp).translate(superscripts)}"


def render_graph_scaling_runtime(data: dict[str, Any], out_path: str) -> None:
    w, h = 940, 560
    ml, mr, mt, mb = 88, 270, 74, 72
    pw, ph = w - ml - mr, h - mt - mb

    records = data["scaling"]["records"]
    fits = data["scaling"]["power_law_fits"]
    extrap = data["scaling"]["extrapolations_50k"]

    series_order = [
        "Naive Kruskal (Complete Graph)",
        "Naive Prim (Complete Graph)",
        "Full Pipeline (Delaunay + Voronoi + EMST)",
        "Delaunay + Kruskal (EMST)",
        "Voronoi Dual Extraction",
    ]

    lx_min = math.log10(150.0)
    lx_max = math.log10(65000.0)
    ly_min = -4.0
    ly_max = 4.0

    def sx(x: float) -> float:
        return ml + (math.log10(x) - lx_min) / (lx_max - lx_min) * pw

    def sy(y: float) -> float:
        return mt + ph - (math.log10(y) - ly_min) / (ly_max - ly_min) * ph

    title = "Spatial Graph Construction: EMST & Voronoi Runtime Scaling (Log–Log)"
    subtitle = "Euclid ERO Perseus Galaxies (N = 200 → 50,000, pure Python standard library)"
    lines = svg_header(w, h, title)
    lines.append(f'  <text x="{ml}" y="32" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="{ml}" y="52" class="subtitle">{escape(subtitle)}</text>')
    lines.append(f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    # Grid lines
    for exp in (2, 3, 4):
        val = 10 ** exp
        x = sx(val)
        lines.append(f'  <line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{x:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">{fmt_pow10(exp)}</text>')
        for m in (2, 5):
            if val * m <= 65000:
                xm = sx(val * m)
                lines.append(f'  <line x1="{xm:.1f}" y1="{mt}" x2="{xm:.1f}" y2="{mt + ph}" stroke="#f1f5f9"/>')
                if val * m == 50000:
                    lines.append(f'  <text x="{xm:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">50k</text>')

    for exp in range(-4, 5):
        y = sy(10 ** exp)
        lines.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{ml - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">{fmt_pow10(exp)}s</text>')

    # Extrapolation dashed lines for Prim & Kruskal to N=50,000
    for name, est_s in [
        ("Naive Kruskal (Complete Graph)", extrap["naive_kruskal_s"]),
        ("Naive Prim (Complete Graph)", extrap["naive_prim_s"]),
    ]:
        last = records[name][-1]
        c = PALETTE[name]
        x1, y1 = sx(last["n"]), sy(last["total_time_s"])
        x2, y2 = sx(50000.0), sy(min(10 ** ly_max, est_s))
        lines.append(
            f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{c}" stroke-width="1.8" stroke-dasharray="6,4" opacity="0.65"/>'
        )
        lines.append(f'  <circle cx="{x2:.1f}" cy="{y2:.1f}" r="4" fill="#fff" stroke="{c}" stroke-width="2"/>')
        lbl = f"~{est_s / 60:.0f} min" if est_s >= 120 else f"~{est_s:.0f}s"
        dy_off = -8 if "Kruskal" in name else 15
        lines.append(
            f'  <text x="{x2 - 6:.1f}" y="{y2 + dy_off:.1f}" text-anchor="end" class="note" '
            f'style="fill:{c};font-weight:600">Est. at 50k: {lbl}</text>'
        )

    # Actual benchmark curves
    for name in series_order:
        rows = records[name]
        c = PALETTE[name]
        pts = [(sx(r["n"]), sy(max(1e-4, r["total_time_s"]))) for r in rows]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        sw = "2.2" if "Full Pipeline" in name else "2.6"
        dash = ' stroke-dasharray="4,2"' if "Full Pipeline" in name else ""
        lines.append(f'  <polyline fill="none" stroke="{c}" stroke-width="{sw}"{dash} points="{poly}"/>')
        for x, y in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{c}" stroke="#fff" stroke-width="1.1"/>')

    lines.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{h - 20}" text-anchor="middle" class="axis-label">'
        f'Number of Perseus Galaxies N (log scale)</text>'
    )
    lines.append(
        f'  <text x="24" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {mt + ph / 2:.1f})">Execution Time [seconds, log scale]</text>'
    )

    # Legend
    lx = ml + pw + 18
    ly = mt + 14
    lines.append(f'  <text x="{lx}" y="{ly}" class="axis-label">Algorithms (Empirical Fit)</text>')
    ly += 24
    short_names = {
        "Naive Kruskal (Complete Graph)": ("Naive Kruskal — Θ(N² log N)", True),
        "Naive Prim (Complete Graph)": ("Naive Prim — Θ(N²)", True),
        "Delaunay + Kruskal (EMST)": ("Delaunay + Kruskal — O(N log N)", True),
        "Voronoi Dual Extraction": ("Voronoi Dual — O(N)", True),
        "Full Pipeline (Delaunay + Voronoi + EMST)": ("Full Pipeline (Del+Vor+EMST)", False),
    }
    for name in series_order:
        c = PALETTE[name]
        p = fits[name]["time_exponent"]
        lbl, _ = short_names[name]
        dash = ' stroke-dasharray="4,2"' if "Full Pipeline" in name else ""
        lines.append(f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{c}" stroke-width="2.8"{dash}/>')
        lines.append(f'  <text x="{lx + 26}" y="{ly}" class="legend" style="font-weight:600">{escape(lbl)}</text>')
        lines.append(f'  <text x="{lx + 26}" y="{ly + 14}" class="note">Measured scaling: ~ N^{p:.2f}</text>')
        ly += 44

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def render_graph_scaling_edges(data: dict[str, Any], out_path: str) -> None:
    w, h = 920, 480
    ml, mr, mt, mb = 88, 240, 74, 68
    pw, ph = w - ml - mr, h - mt - mb

    sizes = data["scaling"]["sizes"]
    del_rows = data["scaling"]["records"]["Delaunay + Kruskal (EMST)"]

    lx_min = math.log10(150.0)
    lx_max = math.log10(65000.0)
    ly_min = 2.0
    ly_max = 9.5

    def sx(x: float) -> float:
        return ml + (math.log10(x) - lx_min) / (lx_max - lx_min) * pw

    def sy(y: float) -> float:
        return mt + ph - (math.log10(y) - ly_min) / (ly_max - ly_min) * ph

    title = "Why Delaunay Triangulation Accelerates EMST: Graph Edge Sparsification"
    subtitle = "Complete Euclidean Graph N(N−1)/2 = Θ(N²) edges vs. Delaunay Subgraph ≤ 3N − 6 = O(N) edges"
    lines = svg_header(w, h, title)
    lines.append(f'  <text x="{ml}" y="32" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="{ml}" y="52" class="subtitle">{escape(subtitle)}</text>')
    lines.append(f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    for exp in (2, 3, 4):
        x = sx(10 ** exp)
        lines.append(f'  <line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{x:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">{fmt_pow10(exp)}</text>')
    x50 = sx(50000.0)
    lines.append(f'  <text x="{x50:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">50k</text>')

    for exp in range(2, 10):
        y = sy(10 ** exp)
        lines.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{ml - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">{fmt_pow10(exp)}</text>')

    comp_pts = [(sx(n), sy(n * (n - 1) / 2)) for n in sizes]
    del_pts = [(sx(r["n"]), sy(r["edges_considered"])) for r in del_rows]
    mst_pts = [(sx(r["n"]), sy(r["n"] - 1)) for r in del_rows]

    # Shaded gap between Complete Graph and Delaunay
    poly_gap = " ".join(f"{x:.1f},{y:.1f}" for x, y in comp_pts + list(reversed(del_pts)))
    lines.append(f'  <polygon points="{poly_gap}" fill="#fee2e2" opacity="0.45"/>')

    for pts, color, sw in [
        (comp_pts, "#dc2626", "2.6"),
        (del_pts, "#2563eb", "2.6"),
        (mst_pts, "#059669", "2.0"),
    ]:
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}" points="{pstr}"/>')
        for x, y in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}" stroke="#fff" stroke-width="1"/>')

    # Annotate 8,333x reduction at N=50,000
    last_n = del_rows[-1]["n"]
    comp_50 = last_n * (last_n - 1) // 2
    del_50 = del_rows[-1]["edges_considered"]
    ratio = comp_50 / del_50
    x_a = sx(last_n) - 8
    y_mid = 0.5 * (sy(comp_50) + sy(del_50))
    lines.append(
        f'  <text x="{x_a:.1f}" y="{y_mid:.1f}" text-anchor="end" class="legend" style="fill:#991b1b;font-weight:700">'
        f'{ratio:,.0f}× fewer edges at N={last_n:,}</text>'
    )
    lines.append(
        f'  <text x="{x_a:.1f}" y="{y_mid + 16:.1f}" text-anchor="end" class="note" style="fill:#991b1b">'
        f'({comp_50 / 1e9:.2f}B → {del_50:,})</text>'
    )

    lines.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{h - 18}" text-anchor="middle" class="axis-label">Number of Galaxies N (log scale)</text>'
    )
    lines.append(
        f'  <text x="24" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {mt + ph / 2:.1f})">Graph Edges Considered [log scale]</text>'
    )

    lx = ml + pw + 18
    ly = mt + 20
    lines.append(f'  <text x="{lx}" y="{ly}" class="axis-label">Graph Structure</text>')
    ly += 26
    for lbl, sub, c in [
        ("Complete Graph K_N", "N(N−1)/2 = Θ(N²)", "#dc2626"),
        ("Delaunay Triangulation", "≤ 3N − 6 = O(N) (exact EMST superset)", "#2563eb"),
        ("Euclidean MST", "N − 1 edges (spanning tree)", "#059669"),
    ]:
        lines.append(f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{c}" stroke-width="2.8"/>')
        lines.append(f'  <text x="{lx + 26}" y="{ly}" class="legend" style="font-weight:600">{escape(lbl)}</text>')
        lines.append(f'  <text x="{lx + 26}" y="{ly + 14}" class="note">{escape(sub)}</text>')
        ly += 44

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def _magma_color(t: float) -> str:
    """Smooth perceptual magma-like colormap for astronomical density maps."""
    t = max(0.0, min(1.0, t))
    stops = [
        (0.00, (11, 16, 36)),
        (0.25, (59, 18, 108)),
        (0.50, (152, 42, 122)),
        (0.75, (235, 114, 72)),
        (1.00, (254, 240, 158)),
    ]
    for k in range(len(stops) - 1):
        t0, c0 = stops[k]
        t1, c1 = stops[k + 1]
        if t <= t1:
            u = (t - t0) / (t1 - t0)
            r = int(c0[0] + u * (c1[0] - c0[0]))
            g = int(c0[1] + u * (c1[1] - c0[1]))
            b = int(c0[2] + u * (c1[2] - c0[2]))
            return f"rgb({r},{g},{b})"
    return "rgb(254,240,158)"


def render_perseus_voronoi(data: dict[str, Any], out_path: str) -> None:
    sci = data["science"]
    cells = sci["viz"]["cells"]
    x_min, x_max, y_min, y_max = sci["bounds_arcsec"]
    ra0, dec0 = sci["center_ra_dec"]
    peak = sci["peak_overdensity"]

    w, h = 920, 720
    ml, mr, mt, mb = 78, 125, 80, 68
    pw, ph = w - ml - mr, h - mt - mb

    # Preserve 1:1 geometric aspect ratio!
    span_x = x_max - x_min
    span_y = y_max - y_min
    scale = min(pw / span_x, ph / span_y)
    draw_w = span_x * scale
    draw_h = span_y * scale
    ox = ml + 0.5 * (pw - draw_w)
    oy = mt + 0.5 * (ph - draw_h)

    # Astronomical convention: East (+x / higher RA) is to the LEFT!
    def sx(x: float) -> float:
        return ox + (x_max - x) * scale

    def sy(y: float) -> float:
        return oy + (y_max - y) * scale

    log_vals = sorted(c["log_dens"] for c in cells)
    vmin = log_vals[int(0.03 * len(log_vals))]
    vmax = log_vals[int(0.99 * len(log_vals))]

    title = f"Perseus Galaxy Cluster (Abell 426): Exact Voronoi Tessellation ({sci['n_galaxies']:,} Bright Galaxies)"
    subtitle = (
        f"Non-parametric local density Σ = 1 / Area_cell | Peak overdensity at "
        f"RA={peak['ra_deg']:.3f}°, Dec={peak['dec_deg']:.3f}° ({peak['density_1ring']:.1f} gal/arcmin²)"
    )
    lines = svg_header(w, h, title, bg="#090d1a")
    lines.append(f'  <text x="{ox:.1f}" y="34" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="{ox:.1f}" y="54" class="subtitle">{escape(subtitle)}</text>')
    lines.append(f'  <rect x="{ox:.1f}" y="{oy:.1f}" width="{draw_w:.1f}" height="{draw_h:.1f}" fill="#0b1024" stroke="#475569"/>')

    # Render every clipped Voronoi polygon!
    for c in cells:
        poly = c["poly"]
        if len(poly) < 3:
            continue
        t = (c["log_dens"] - vmin) / (vmax - vmin + 1e-9)
        col = _magma_color(t)
        pstr = " ".join(f"{sx(px):.1f},{sy(py):.1f}" for px, py in poly)
        lines.append(f'  <polygon points="{pstr}" fill="{col}" stroke="#0b1024" stroke-width="0.28"/>')

    # Highlight peak overdensity location
    px_c = sx(peak["x_arcsec"])
    py_c = sy(peak["y_arcsec"])
    lines.append(f'  <circle cx="{px_c:.1f}" cy="{py_c:.1f}" r="11" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="3,2"/>')
    lines.append(f'  <circle cx="{px_c:.1f}" cy="{py_c:.1f}" r="2.5" fill="#38bdf8"/>')
    lines.append(
        f'  <text x="{px_c + 14:.1f}" y="{py_c + 4:.1f}" class="legend" style="fill:#38bdf8;font-weight:700">'
        f'Peak Density ({peak["ra_deg"]:.2f}°, {peak["dec_deg"]:.2f}°)</text>'
    )

    # Coordinate ticks (arcmin offsets + approximate RA/Dec)
    cos_d0 = math.cos(math.radians(dec0))
    for k in range(5):
        frac = k / 4.0
        xv = x_max - frac * span_x
        yv = y_min + frac * span_y
        ra_v = ra0 + (xv / 3600.0) / cos_d0
        dec_v = dec0 + (yv / 3600.0)
        lines.append(f'  <text x="{ox + frac * draw_w:.1f}" y="{oy + draw_h + 18:.1f}" text-anchor="middle" class="tick">{ra_v:.2f}°</text>')
        lines.append(f'  <text x="{ox - 8:.1f}" y="{oy + draw_h - frac * draw_h + 4:.1f}" text-anchor="end" class="tick">{dec_v:.2f}°</text>')

    lines.append(f'  <text x="{ox + draw_w / 2:.1f}" y="{h - 18}" text-anchor="middle" class="axis-label">Right Ascension J2000 [deg] (East ←)</text>')
    lines.append(
        f'  <text x="22" y="{oy + draw_h / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 22 {oy + draw_h / 2:.1f})">Declination J2000 [deg]</text>'
    )

    # Colorbar
    cbx = ox + draw_w + 26
    cby = oy + 20
    cbw = 18
    cbh = draw_h - 40
    steps = 40
    for s in range(steps):
        frac = s / (steps - 1)
        yy = cby + cbh - (s + 1) * (cbh / steps)
        lines.append(
            f'  <rect x="{cbx:.1f}" y="{yy:.1f}" width="{cbw}" height="{cbh / steps + 0.8:.1f}" fill="{_magma_color(frac)}"/>'
        )
    lines.append(f'  <rect x="{cbx:.1f}" y="{cby:.1f}" width="{cbw}" height="{cbh:.1f}" fill="none" stroke="#64748b"/>')
    for k in range(5):
        frac = k / 4.0
        lv = vmin + frac * (vmax - vmin)
        val = 10 ** lv
        yy = cby + cbh - frac * cbh
        lines.append(f'  <text x="{cbx + cbw + 8:.1f}" y="{yy + 4:.1f}" class="tick">{val:.1f}</text>')
    lines.append(f'  <text x="{cbx + 4:.1f}" y="{cby - 10:.1f}" class="note" style="font-weight:600">gal / arcmin²</text>')

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def render_perseus_mst(data: dict[str, Any], out_path: str) -> None:
    sci = data["science"]
    pts = sci["viz"]["points"]
    edges = sci["viz"]["mst_edges"]
    cut = sci["primary_cutoff_arcsec"]
    x_min, x_max, y_min, y_max = sci["bounds_arcsec"]
    ra0, dec0 = sci["center_ra_dec"]

    w, h = 920, 720
    ml, mr, mt, mb = 78, 160, 80, 68
    pw, ph = w - ml - mr, h - mt - mb

    span_x = x_max - x_min
    span_y = y_max - y_min
    scale = min(pw / span_x, ph / span_y)
    draw_w = span_x * scale
    draw_h = span_y * scale
    ox = ml + 0.5 * (pw - draw_w)
    oy = mt + 0.5 * (ph - draw_h)

    def sx(x: float) -> float:
        return ox + (x_max - x) * scale

    def sy(y: float) -> float:
        return oy + (y_max - y) * scale

    group_colors = [
        "#f97316", "#38bdf8", "#a855f7", "#22c55e",
        "#eab308", "#ec4899", "#14b8a6", "#f43f5e",
    ]

    title = f"Perseus Galaxy Cluster: Euclidean MST Filament Network ({sci['n_galaxies']:,} Bright Galaxies)"
    subtitle = (
        f"Pruned at l_cut = 0.7 × mean ({cut:.1f}\") → {sci['significant_group_count']} dense galaxy groups "
        f"(≥15 members), {sci['voronoi_density_ratio']:.2f}× Voronoi overdensity vs. field"
    )
    lines = svg_header(w, h, title, bg="#090d1a")
    lines.append(f'  <text x="{ox:.1f}" y="34" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="{ox:.1f}" y="54" class="subtitle">{escape(subtitle)}</text>')
    lines.append(f'  <rect x="{ox:.1f}" y="{oy:.1f}" width="{draw_w:.1f}" height="{draw_h:.1f}" fill="#0b1024" stroke="#475569"/>')

    # Draw pruned (long) background MST edges faintly
    for u, v, wlen in edges:
        if wlen > cut:
            x1, y1, _ = pts[u]
            x2, y2, _ = pts[v]
            lines.append(
                f'  <line x1="{sx(x1):.1f}" y1="{sy(y1):.1f}" x2="{sx(x2):.1f}" y2="{sy(y2):.1f}" '
                f'stroke="#334155" stroke-width="0.45" opacity="0.55"/>'
            )

    # Draw short filament edges (<= cut), colored by significant group ID
    for u, v, wlen in edges:
        if wlen <= cut:
            x1, y1, gu = pts[u]
            x2, y2, _ = pts[v]
            if 0 <= gu < len(group_colors):
                col = group_colors[gu]
                sw = "1.35"
                op = "0.92"
            elif gu >= 0:
                col = "#94a3b8"
                sw = "1.0"
                op = "0.8"
            else:
                col = "#64748b"
                sw = "0.7"
                op = "0.65"
            lines.append(
                f'  <line x1="{sx(x1):.1f}" y1="{sy(y1):.1f}" x2="{sx(x2):.1f}" y2="{sy(y2):.1f}" '
                f'stroke="{col}" stroke-width="{sw}" opacity="{op}"/>'
            )

    # Overlay nodes belonging to top 8 significant galaxy groups
    for x, y, g in pts:
        if 0 <= g < len(group_colors):
            lines.append(
                f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="1.4" fill="{group_colors[g]}" opacity="0.9"/>'
            )

    # Coordinate ticks
    cos_d0 = math.cos(math.radians(dec0))
    for k in range(5):
        frac = k / 4.0
        xv = x_max - frac * span_x
        yv = y_min + frac * span_y
        ra_v = ra0 + (xv / 3600.0) / cos_d0
        dec_v = dec0 + (yv / 3600.0)
        lines.append(f'  <text x="{ox + frac * draw_w:.1f}" y="{oy + draw_h + 18:.1f}" text-anchor="middle" class="tick">{ra_v:.2f}°</text>')
        lines.append(f'  <text x="{ox - 8:.1f}" y="{oy + draw_h - frac * draw_h + 4:.1f}" text-anchor="end" class="tick">{dec_v:.2f}°</text>')

    lines.append(f'  <text x="{ox + draw_w / 2:.1f}" y="{h - 18}" text-anchor="middle" class="axis-label">Right Ascension J2000 [deg] (East ←)</text>')
    lines.append(
        f'  <text x="22" y="{oy + draw_h / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 22 {oy + draw_h / 2:.1f})">Declination J2000 [deg]</text>'
    )

    # Side legend of top galaxy groupings
    lx = ox + draw_w + 18
    ly = oy + 18
    lines.append(f'  <text x="{lx}" y="{ly}" class="axis-label">Top MST Groups</text>')
    ly += 22
    for idx, g in enumerate(sci["top_groups"][:8]):
        col = group_colors[idx]
        lines.append(f'  <circle cx="{lx + 6}" cy="{ly - 4}" r="4.2" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 16}" y="{ly}" class="legend">#{g["group_rank"]}: {g["size"]} gal</text>')
        lines.append(f'  <text x="{lx + 16}" y="{ly + 13}" class="note">Σ={g["median_voronoi_density"]:.1f}/arcmin²</text>')
        ly += 34

    ly += 10
    lines.append(f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'  <text x="{lx + 22}" y="{ly}" class="note">Pruned (&gt;{cut:.1f}")</text>')

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    with open(INPUT_JSON, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    render_graph_scaling_runtime(data, os.path.join(RESULTS_DIR, "graph_scaling_runtime.svg"))
    render_graph_scaling_edges(data, os.path.join(RESULTS_DIR, "graph_scaling_edges.svg"))
    render_perseus_voronoi(data, os.path.join(RESULTS_DIR, "perseus_voronoi_density.svg"))
    render_perseus_mst(data, os.path.join(RESULTS_DIR, "perseus_mst_filaments.svg"))
    print("Generated 4 spatial graph SVG charts in results/:")
    for fn in (
        "graph_scaling_runtime.svg",
        "graph_scaling_edges.svg",
        "perseus_voronoi_density.svg",
        "perseus_mst_filaments.svg",
    ):
        print(f"  - results/{fn}")


if __name__ == "__main__":
    main()
