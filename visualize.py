"""Pure-Python SVG chart generator for the Perseus Cross-Matching benchmarks.

Generates publication-quality vector graphics (SVG) directly from
`results/benchmark_results.json` using zero third-party packages:
  1. results/scaling_runtime.svg         - Log-log runtime vs. N with Big-O guides
  2. results/scaling_operations.svg      - Log-log distance evaluations vs. N
  3. results/radius_sensitivity.svg      - Runtime & HEALPix boundary loss vs. radius
  4. results/perseus_astronomy.svg       - Perseus Color-Magnitude Diagram & Sky Density Map
"""

from __future__ import annotations

import json
import math
import os
from html import escape
from typing import Any

RESULTS_DIR = "results"
INPUT_JSON = os.path.join(RESULTS_DIR, "benchmark_results.json")

PALETTE = {
    "Brute Force": "#dc2626",
    "Plane Sweep (Dec Sort + Bisect)": "#d97706",
    "3D KD-Tree": "#2563eb",
    "Spatial Hash Grid (3x3)": "#059669",
    "HEALPix Hash Join (nest4096)": "#7c3aed",
}

SHORT_LABELS = {
    "Brute Force": "Brute Force — Θ(N²)",
    "Plane Sweep (Dec Sort + Bisect)": "Plane Sweep (Dec Sort + Bisect)",
    "3D KD-Tree": "3D KD-Tree — O(N log N)",
    "Spatial Hash Grid (3x3)": "Spatial Hash Grid (3×3) — O(N)",
    "HEALPix Hash Join (nest4096)": "HEALPix Hash Join (approx) — O(N)",
}


def svg_header(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f"  <title>{escape(title)}</title>",
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; fill: #1e293b; }",
        "    .title { font-size: 18px; font-weight: 700; }",
        "    .subtitle { font-size: 12.5px; fill: #475569; }",
        "    .axis-label { font-size: 13px; font-weight: 600; fill: #334155; }",
        "    .tick { font-size: 11px; fill: #475569; }",
        "    .legend { font-size: 11.5px; fill: #1e293b; }",
        "    .note { font-size: 10.5px; fill: #64748b; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
    ]


def fmt_pow10(exp: int) -> str:
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"10{str(exp).translate(superscripts)}"


def render_loglog_chart(
    data: dict[str, Any],
    y_key: str,
    title: str,
    subtitle: str,
    y_label: str,
    out_path: str,
    include_bf_extrap: bool = False,
) -> None:
    w, h = 920, 560
    ml, mr, mt, mb = 88, 250, 74, 72
    pw, ph = w - ml - mr, h - mt - mb

    records = data["scaling"]["records"]
    fits = data["scaling"]["power_law_fits"]

    all_x: list[float] = []
    all_y: list[float] = []
    for rows in records.values():
        for r in rows:
            if r["n"] > 0 and r[y_key] > 0:
                all_x.append(float(r["n"]))
                all_y.append(float(r[y_key]))

    lx_min = math.floor(math.log10(min(all_x)) * 2) / 2
    lx_max = math.ceil(math.log10(max(all_x)) * 2) / 2
    ly_min = math.floor(math.log10(min(all_y)))
    ly_max = math.ceil(math.log10(max(all_y)))
    if include_bf_extrap:
        ly_max = max(ly_max, 4)

    def sx(x: float) -> float:
        return ml + (math.log10(x) - lx_min) / (lx_max - lx_min) * pw

    def sy(y: float) -> float:
        return mt + ph - (math.log10(y) - ly_min) / (ly_max - ly_min) * ph

    lines = svg_header(w, h, title)
    lines.append(f'  <text x="{ml}" y="32" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="{ml}" y="52" class="subtitle">{escape(subtitle)}</text>')
    lines.append(f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    # Grid lines (log10 decades)
    for exp in range(int(math.ceil(lx_min)), int(math.floor(lx_max)) + 1):
        val = 10 ** exp
        x = sx(val)
        lines.append(f'  <line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{x:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">{fmt_pow10(exp)}</text>')
        for m in (2, 5):
            if val * m <= 10 ** lx_max:
                xm = sx(val * m)
                lines.append(f'  <line x1="{xm:.1f}" y1="{mt}" x2="{xm:.1f}" y2="{mt + ph}" stroke="#f1f5f9"/>')

    for exp in range(int(ly_min), int(ly_max) + 1):
        y = sy(10 ** exp)
        lines.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{ml - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">{fmt_pow10(exp)}</text>')

    # Reference Big-O slope guides (subtle dashed gray)
    x_ref_lo, x_ref_hi = 1000.0, 150000.0
    if y_key == "total_time_s":
        # Anchor O(N) and O(N^2) guides
        for slope, label, anchor_y in [(1.0, "slope O(N)", 0.008), (2.0, "slope O(N²)", 0.09)]:
            x0, x1 = x_ref_lo, x_ref_hi
            y0 = anchor_y
            y1 = anchor_y * ((x1 / x0) ** slope)
            if y1 > 10 ** ly_max:
                x1 = x0 * ((10 ** ly_max) / y0) ** (1.0 / slope)
                y1 = 10 ** ly_max
            lines.append(
                f'  <line x1="{sx(x0):.1f}" y1="{sy(y0):.1f}" x2="{sx(x1):.1f}" y2="{sy(y1):.1f}" '
                f'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5,5"/>'
            )
            lines.append(
                f'  <text x="{sx(x1) - 4:.1f}" y="{sy(y1) - 6:.1f}" text-anchor="end" class="note">{escape(label)}</text>'
            )

    # Extrapolated Brute Force dashed projection
    if include_bf_extrap and records["Brute Force"]:
        bf_last = records["Brute Force"][-1]
        extrap_s = data["scaling"]["brute_force_extrapolation"]["est_max_n_equal_s"]
        max_n = data["scaling"]["sizes"][-1]
        if extrap_s <= 10 ** ly_max:
            x1, y1 = sx(bf_last["n"]), sy(bf_last[y_key])
            x2, y2 = sx(max_n), sy(extrap_s)
            lines.append(
                f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{PALETTE["Brute Force"]}" stroke-width="1.8" stroke-dasharray="6,4" opacity="0.65"/>'
            )
            lines.append(
                f'  <circle cx="{x2:.1f}" cy="{y2:.1f}" r="4" fill="#ffffff" stroke="{PALETTE["Brute Force"]}" stroke-width="2"/>'
            )
            lines.append(
                f'  <text x="{x2 - 8:.1f}" y="{y2 + 16:.1f}" text-anchor="end" class="note" style="fill:#dc2626;font-weight:600">'
                f'Extrapolated: ~{extrap_s/3600:.1f} hrs</text>'
            )

    # Plot each algorithm series
    for name, rows in records.items():
        color = PALETTE[name]
        pts = [(sx(r["n"]), sy(r[y_key])) for r in rows if r[y_key] > 0]
        if not pts:
            continue
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        lines.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" points="{poly}"/>'
        )
        for x, y in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')

    # Axis labels
    lines.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{h - 20}" text-anchor="middle" class="axis-label">'
        f'Catalog Size N = M (sources per catalog, log scale)</text>'
    )
    lines.append(
        f'  <text x="24" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 24 {mt + ph / 2:.1f})">{escape(y_label)}</text>'
    )

    # Legend with empirical exponents
    lx = ml + pw + 18
    ly = mt + 14
    lines.append(f'  <text x="{lx}" y="{ly}" class="axis-label">Algorithms (Empirical Fit)</text>')
    ly += 24
    exp_key = "time_exponent" if y_key == "total_time_s" else "eval_exponent"
    for name in records:
        color = PALETTE[name]
        p = fits[name][exp_key]
        lines.append(f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'  <circle cx="{lx + 10}" cy="{ly - 4}" r="3.5" fill="{color}"/>')
        lines.append(f'  <text x="{lx + 28}" y="{ly}" class="legend" style="font-weight:600">{escape(name.split(" (")[0])}</text>')
        lines.append(f'  <text x="{lx + 28}" y="{ly + 14}" class="note">Empirical: ~ N^{p:.2f}</text>')
        ly += 42

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def render_radius_chart(data: dict[str, Any], out_path: str) -> None:
    rs = data["radius_sensitivity"]
    rows = rs["rows"]
    w, h = 920, 480
    ml, mr, mt, mb = 74, 240, 74, 68
    pw, ph = w - ml - mr, h - mt - mb

    radii = [r["radius_arcsec"] for r in rows]
    algos = [
        "Plane Sweep (Dec Sort + Bisect)",
        "3D KD-Tree",
        "Spatial Hash Grid (3x3)",
        "HEALPix Hash Join (nest4096)",
    ]
    max_t = max(r["algorithms"][a]["total_time_s"] for r in rows for a in algos) * 1.12
    max_loss = max(r["healpix_boundary_loss_pct"] for r in rows) * 1.2

    def sx(idx: int) -> float:
        return ml + (idx / (len(radii) - 1)) * pw

    def sy_t(val: float) -> float:
        return mt + ph - (val / max_t) * ph

    def sy_loss(val: float) -> float:
        return mt + ph - (val / max_loss) * ph

    title = f"Search Radius Sensitivity & HEALPix Boundary Recall Loss (N = M = {rs['n']:,})"
    subtitle = "Runtime vs. angular match tolerance r (left axis) and HEALPix nest4096 exact-key miss rate (right axis, dashed)"
    lines = svg_header(w, h, title)
    lines.append(f'  <text x="{ml}" y="32" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="{ml}" y="52" class="subtitle">{escape(subtitle)}</text>')
    lines.append(f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    # Horizontal grid & left/right Y ticks
    for k in range(6):
        frac = k / 5.0
        y = mt + ph - frac * ph
        t_val = frac * max_t
        l_val = frac * max_loss
        lines.append(f'  <line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{t_val:.2f}s</text>')
        lines.append(
            f'  <text x="{ml + pw + 8}" y="{y + 4:.1f}" text-anchor="start" class="tick" style="fill:#7c3aed">{l_val:.1f}%</text>'
        )

    # X ticks
    for idx, rad in enumerate(radii):
        x = sx(idx)
        lines.append(f'  <line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#f1f5f9"/>')
        lines.append(f'  <text x="{x:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="tick">{rad:g}"</text>')

    # Plot runtime series
    for name in algos:
        color = PALETTE[name]
        pts = [(sx(i), sy_t(r["algorithms"][name]["total_time_s"])) for i, r in enumerate(rows)]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly}"/>')
        for x, y in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{color}" stroke="#fff" stroke-width="1"/>')

    # Plot HEALPix miss rate on secondary axis
    loss_pts = [(sx(i), sy_loss(r["healpix_boundary_loss_pct"])) for i, r in enumerate(rows)]
    poly_loss = " ".join(f"{x:.1f},{y:.1f}" for x, y in loss_pts)
    lines.append(
        f'  <polyline fill="none" stroke="#9333ea" stroke-width="2.2" stroke-dasharray="6,4" points="{poly_loss}"/>'
    )
    for (x, y), r in zip(loss_pts, rows):
        lines.append(f'  <rect x="{x - 3.5:.1f}" y="{y - 3.5:.1f}" width="7" height="7" fill="#9333ea" stroke="#fff"/>')
        lines.append(
            f'  <text x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle" class="note" style="fill:#7c3aed;font-weight:600">'
            f'{r["healpix_boundary_loss_pct"]:.2f}%</text>'
        )

    # Axis labels
    lines.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{h - 18}" text-anchor="middle" class="axis-label">Angular Match Radius r [arcsec]</text>'
    )
    lines.append(
        f'  <text x="20" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 20 {mt + ph / 2:.1f})">Total Runtime [seconds]</text>'
    )
    lines.append(
        f'  <text x="{ml + pw + 56}" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'style="fill:#7c3aed" transform="rotate(90 {ml + pw + 56} {mt + ph / 2:.1f})">HEALPix Boundary Miss Rate [%]</text>'
    )

    # Legend
    lx = ml + pw + 80
    ly = mt + 18
    lines.append(f'  <text x="{lx}" y="{ly}" class="axis-label">Series</text>')
    ly += 24
    for name in algos:
        c = PALETTE[name]
        lines.append(f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{c}" stroke-width="2.6"/>')
        lines.append(f'  <text x="{lx + 24}" y="{ly}" class="legend">{escape(name.split(" (")[0])}</text>')
        ly += 26
    lines.append(f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="#9333ea" stroke-width="2.2" stroke-dasharray="5,3"/>')
    lines.append(f'  <text x="{lx + 24}" y="{ly}" class="legend" style="fill:#7c3aed">HEALPix Miss %</text>')

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def render_perseus_astronomy_chart(data: dict[str, Any], out_path: str) -> None:
    sci = data["full_catalog"]["science"]
    w, h = 980, 490
    title = "Euclid ERO Perseus Cluster: Cross-Matched VIS × NISP-H Scientific Output"
    subtitle = (
        f"{sci['matched_vis_h']:,} matched sources within 1.0\" "
        f"(median astrometric offset = {sci['sep_median_arcsec']:.3f}\", "
        f"{sci['matched_all_3_nisp_bands']:,} detected across VIS + Y + J + H)"
    )
    lines = svg_header(w, h, title)
    lines.append(f'  <text x="56" y="32" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="56" y="52" class="subtitle">{escape(subtitle)}</text>')

    # Left Panel: Color-Magnitude Diagram (H_E vs VIS - H_E)
    lx, ly, lw, lh = 64, 90, 400, 325
    lines.append(f'  <text x="{lx + lw / 2:.1f}" y="{ly - 10}" text-anchor="middle" class="axis-label">Color–Magnitude Diagram (VIS − H vs. H)</text>')
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#0f172a" stroke="#334155"/>')

    mag_min, mag_max = 14.0, 24.5
    col_min, col_max = -0.8, 4.5

    def cmx(mag: float) -> float:
        return lx + (mag - mag_min) / (mag_max - mag_min) * lw

    def cmy(col: float) -> float:
        return ly + lh - (col - col_min) / (col_max - col_min) * lh

    for m in range(15, 25, 2):
        x = cmx(float(m))
        lines.append(f'  <line x1="{x:.1f}" y1="{ly}" x2="{x:.1f}" y2="{ly + lh}" stroke="#1e293b"/>')
        lines.append(f'  <text x="{x:.1f}" y="{ly + lh + 18}" text-anchor="middle" class="tick">{m}</text>')
    for c in range(0, 5):
        y = cmy(float(c))
        lines.append(f'  <line x1="{lx}" y1="{y:.1f}" x2="{lx + lw}" y2="{y:.1f}" stroke="#1e293b"/>')
        lines.append(f'  <text x="{lx - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{c}</text>')

    # Plot galaxies then stars
    for mag, col in sci["cmd_galaxies_sample"]:
        if mag_min <= mag <= mag_max and col_min <= col <= col_max:
            lines.append(
                f'  <circle cx="{cmx(mag):.1f}" cy="{cmy(col):.1f}" r="1.2" fill="#f97316" opacity="0.32"/>'
            )
    for mag, col in sci["cmd_stars_sample"]:
        if mag_min <= mag <= mag_max and col_min <= col <= col_max:
            lines.append(
                f'  <circle cx="{cmx(mag):.1f}" cy="{cmy(col):.1f}" r="1.2" fill="#38bdf8" opacity="0.40"/>'
            )

    lines.append(f'  <text x="{lx + lw / 2:.1f}" y="{ly + lh + 42}" text-anchor="middle" class="axis-label">NISP H Magnitude (mag_auto)</text>')
    lines.append(
        f'  <text x="20" y="{ly + lh / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 20 {ly + lh / 2:.1f})">Optical–IR Color (VIS − H) [mag]</text>'
    )
    # Mini legend inside CMD
    lines.append(f'  <rect x="{lx + 10}" y="{ly + 10}" width="170" height="44" fill="#0f172a" fill-opacity="0.82" stroke="#334155" rx="4"/>')
    lines.append(f'  <circle cx="{lx + 24}" cy="{ly + 25}" r="3.5" fill="#f97316"/>')
    lines.append(f'  <text x="{lx + 34}" y="{ly + 29}" class="tick" style="fill:#f8fafc">Galaxies (class_star ≤ 0.2)</text>')
    lines.append(f'  <circle cx="{lx + 24}" cy="{ly + 43}" r="3.5" fill="#38bdf8"/>')
    lines.append(f'  <text x="{lx + 34}" y="{ly + 47}" class="tick" style="fill:#f8fafc">Stars (class_star ≥ 0.8)</text>')

    # Right Panel: Sky Density Map (RA vs Dec, astronomical RA increases leftwards)
    rx, ry, rw, rh = 535, 90, 390, 325
    lines.append(f'  <text x="{rx + rw / 2:.1f}" y="{ry - 10}" text-anchor="middle" class="axis-label">Perseus Cluster Sky Density (Matched VIS × H)</text>')
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#0f172a" stroke="#334155"/>')

    grid = sci["sky_density_grid"]
    ny = len(grid)
    nx = len(grid[0])
    vmax = max(max(row) for row in grid) or 1
    cw = rw / nx
    ch = rh / ny

    def heat_color(val: int) -> str:
        t = math.sqrt(val / vmax)
        # Deep indigo -> teal -> amber -> bright yellow
        if t < 0.35:
            u = t / 0.35
            r_c = int(15 + u * 20)
            g_c = int(23 + u * 85)
            b_c = int(42 + u * 110)
        elif t < 0.7:
            u = (t - 0.35) / 0.35
            r_c = int(35 + u * 205)
            g_c = int(108 + u * 55)
            b_c = int(152 - u * 110)
        else:
            u = (t - 0.7) / 0.3
            r_c = int(240 + u * 15)
            g_c = int(163 + u * 85)
            b_c = int(42 + u * 150)
        return f"rgb({r_c},{g_c},{b_c})"

    for j in range(ny):
        for i in range(nx):
            v = grid[j][i]
            if v <= 0:
                continue
            # Astronomical convention: RA increases to the left
            px = rx + (nx - 1 - i) * cw
            py = ry + (ny - 1 - j) * ch
            lines.append(
                f'  <rect x="{px:.2f}" y="{py:.2f}" width="{cw + 0.4:.2f}" height="{ch + 0.4:.2f}" fill="{heat_color(v)}"/>'
            )

    b = sci["sky_bounds"]
    for k in range(5):
        frac = k / 4.0
        ra_val = b["ra_max"] - frac * (b["ra_max"] - b["ra_min"])
        dec_val = b["dec_min"] + frac * (b["dec_max"] - b["dec_min"])
        lines.append(f'  <text x="{rx + frac * rw:.1f}" y="{ry + rh + 18}" text-anchor="middle" class="tick">{ra_val:.2f}°</text>')
        lines.append(f'  <text x="{rx - 8}" y="{ry + rh - frac * rh + 4:.1f}" text-anchor="end" class="tick">{dec_val:.2f}°</text>')

    lines.append(f'  <text x="{rx + rw / 2:.1f}" y="{ry + rh + 42}" text-anchor="middle" class="axis-label">Right Ascension J2000 [deg]</text>')
    lines.append(
        f'  <text x="{rx - 48}" y="{ry + rh / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {rx - 48} {ry + rh / 2:.1f})">Declination J2000 [deg]</text>'
    )

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    with open(INPUT_JSON, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    render_loglog_chart(
        data,
        y_key="total_time_s",
        title="Astronomical Catalog Cross-Matching: Runtime Scaling (Log–Log)",
        subtitle="Euclid ERO Perseus Cluster (VIS × NISP-H, r = 1.0\", pure Python standard library)",
        y_label="Total Execution Time [seconds, log scale]",
        out_path=os.path.join(RESULTS_DIR, "scaling_runtime.svg"),
        include_bf_extrap=True,
    )
    render_loglog_chart(
        data,
        y_key="distance_evals",
        title="Hardware-Independent Complexity: Pairwise Distance Evaluations vs. N",
        subtitle="Exact count of 3D chord-distance evaluations across catalog sizes N = M (r = 1.0\")",
        y_label="Pairwise Distance Evaluations [log scale]",
        out_path=os.path.join(RESULTS_DIR, "scaling_operations.svg"),
        include_bf_extrap=False,
    )
    render_radius_chart(data, os.path.join(RESULTS_DIR, "radius_sensitivity.svg"))
    render_perseus_astronomy_chart(data, os.path.join(RESULTS_DIR, "perseus_astronomy.svg"))
    print("Generated 4 SVG charts in results/:")
    for fname in (
        "scaling_runtime.svg",
        "scaling_operations.svg",
        "radius_sensitivity.svg",
        "perseus_astronomy.svg",
    ):
        print(f"  - results/{fname}")


if __name__ == "__main__":
    main()
