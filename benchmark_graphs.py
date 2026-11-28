"""Verification, scaling benchmarks, and astrophysical spatial graph analysis
(Delaunay Triangulation, Voronoi Tessellation, and Euclidean MST) on the
NOIRLab Euclid ERO Perseus Galaxy Cluster dataset.

Pure Python standard library only.
Outputs:
  - results/graph_benchmark_results.json
  - results/perseus_voronoi_mst_galaxies.csv
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import time
from typing import Any

from benchmark import fit_power_law
from catalog_io import Source, load_catalog, sample_catalog
from spatial_graphs import (
    Point2D,
    build_voronoi_from_delaunay,
    delaunay_triangulate,
    emst_delaunay_kruskal,
    emst_kruskal_complete,
    emst_prim_complete,
    extract_mst_clusters,
    project_gnomonic,
)

VIS_CSV = "euclid_ero_perseus_vis_filtered.csv"
RESULTS_DIR = "results"


def verify_geometry_and_mst(galaxies: list[Source]) -> list[dict[str, Any]]:
    """Verify 100% EMST weight agreement and Voronoi area conservation."""
    print("\n=== 1. Computational Geometry & EMST Correctness Verification ===")
    checks: list[dict[str, Any]] = []
    for n in (300, 1000):
        sub = sample_catalog(galaxies, n, seed=17 + n)
        pts, _, bounds = project_gnomonic(sub)
        actual_n = len(pts)

        prim = emst_prim_complete(pts)
        kruskal = emst_kruskal_complete(pts)
        del_mst, del_res = emst_delaunay_kruskal(pts)
        vor = build_voronoi_from_delaunay(del_res, bounds)

        # 1. Exact EMST weight equivalence across all 3 algorithms
        diff_pk = abs(prim.total_weight_arcsec - kruskal.total_weight_arcsec)
        diff_pd = abs(prim.total_weight_arcsec - del_mst.total_weight_arcsec)
        assert len(prim.edges) == actual_n - 1
        assert len(kruskal.edges) == actual_n - 1
        assert len(del_mst.edges) == actual_n - 1
        assert diff_pk < 1e-7, f"Prim vs Kruskal mismatch: {diff_pk}"
        assert diff_pd < 1e-7, f"Prim vs Delaunay-Kruskal mismatch: {diff_pd}"

        # 2. Planar graph edge bound: |E(DT)| <= 3N - 6
        assert len(del_res.edges) <= 3 * actual_n - 6

        # 3. Verify all real Delaunay triangles are strictly CCW
        xs, ys = del_res.xs, del_res.ys
        for a, b, c in del_res.triangles:
            area2 = (xs[b] - xs[a]) * (ys[c] - ys[a]) - (ys[b] - ys[a]) * (xs[c] - xs[a])
            assert area2 > 0.0, f"Non-CCW triangle detected: {(a, b, c)}, area2={area2}"

        # 4. Exact Voronoi area conservation within Perseus bounding box
        area_err_pct = (
            abs(vor.total_area_arcsec2 - vor.expected_box_area_arcsec2)
            / vor.expected_box_area_arcsec2
            * 100.0
        )
        assert area_err_pct < 1e-4, f"Voronoi area conservation error: {area_err_pct}%"

        print(
            f"  N={actual_n:4d}: Prim={prim.total_weight_arcsec:.4f}\" | "
            f"Kruskal={kruskal.total_weight_arcsec:.4f}\" | "
            f"Delaunay+Kruskal={del_mst.total_weight_arcsec:.4f}\" "
            f"(max diff={max(diff_pk, diff_pd):.2e}\")"
        )
        print(
            f"          Delaunay edges={len(del_res.edges):,} (<= {3*actual_n-6:,}), "
            f"Voronoi area conservation error={area_err_pct:.2e}%"
        )
        checks.append(
            {
                "n": actual_n,
                "mst_total_weight_arcsec": prim.total_weight_arcsec,
                "prim_vs_kruskal_diff": diff_pk,
                "prim_vs_delaunay_diff": diff_pd,
                "delaunay_edges": len(del_res.edges),
                "delaunay_triangles": len(del_res.triangles),
                "voronoi_area_err_pct": area_err_pct,
            }
        )
    return checks


def run_graph_scaling(galaxies: list[Source]) -> dict[str, Any]:
    """Benchmark EMST (Prim, Kruskal, Delaunay+Kruskal) and Voronoi scaling."""
    print("\n=== 2. Spatial Graph Empirical Scaling Benchmark (Perseus Galaxies) ===")
    sizes = [200, 500, 1000, 2000, 5000, 10000, 25000, 50000]
    kruskal_cap = 2000
    prim_cap = 5000
    mem_sizes = {1000, 2000, 5000, 10000, 50000}

    records: dict[str, list[dict[str, Any]]] = {
        "Naive Kruskal (Complete Graph)": [],
        "Naive Prim (Complete Graph)": [],
        "Delaunay + Kruskal (EMST)": [],
        "Voronoi Dual Extraction": [],
        "Full Pipeline (Delaunay + Voronoi + EMST)": [],
    }

    for n in sizes:
        sub = sample_catalog(galaxies, n, seed=42)
        pts, _, bounds = project_gnomonic(sub)
        actual_n = len(pts)
        print(f"\n  --- N = {actual_n:,} galaxies ---")

        if n <= kruskal_cap:
            res = emst_kruskal_complete(pts, track_memory=False)
            mem_kb = None
            if n in mem_sizes:
                mem_kb = round(emst_kruskal_complete(pts, track_memory=True).peak_memory_kb, 1)
            records["Naive Kruskal (Complete Graph)"].append(
                {
                    "n": actual_n,
                    "prep_time_s": res.prep_time_s,
                    "mst_time_s": res.mst_time_s,
                    "total_time_s": res.total_time_s,
                    "edges_considered": res.edges_considered,
                    "peak_memory_kb": mem_kb,
                }
            )
            ms = f" | mem={mem_kb:,.0f} KB" if mem_kb is not None else ""
            print(
                f"    Naive Kruskal (Complete)   : total={res.total_time_s:7.4f}s "
                f"| edges={res.edges_considered:10,d}{ms}"
            )

        if n <= prim_cap:
            res = emst_prim_complete(pts, track_memory=False)
            mem_kb = None
            if n in mem_sizes:
                mem_kb = round(emst_prim_complete(pts, track_memory=True).peak_memory_kb, 1)
            records["Naive Prim (Complete Graph)"].append(
                {
                    "n": actual_n,
                    "prep_time_s": res.prep_time_s,
                    "mst_time_s": res.mst_time_s,
                    "total_time_s": res.total_time_s,
                    "edges_considered": res.edges_considered,
                    "peak_memory_kb": mem_kb,
                }
            )
            ms = f" | mem={mem_kb:,.0f} KB" if mem_kb is not None else ""
            print(
                f"    Naive Prim (Complete)      : total={res.total_time_s:7.4f}s "
                f"| edges={res.edges_considered:10,d}{ms}"
            )

        # Delaunay + Kruskal EMST
        mst_res, del_res = emst_delaunay_kruskal(pts, track_memory=False)
        mem_kb = None
        if n in mem_sizes:
            mem_mst, _ = emst_delaunay_kruskal(pts, track_memory=True)
            mem_kb = round(mem_mst.peak_memory_kb, 1)

        vor_res = build_voronoi_from_delaunay(del_res, bounds)
        area_err = (
            abs(vor_res.total_area_arcsec2 - vor_res.expected_box_area_arcsec2)
            / vor_res.expected_box_area_arcsec2
            * 100.0
        )

        records["Delaunay + Kruskal (EMST)"].append(
            {
                "n": actual_n,
                "prep_time_s": mst_res.prep_time_s,
                "mst_time_s": mst_res.mst_time_s,
                "total_time_s": mst_res.total_time_s,
                "edges_considered": mst_res.edges_considered,
                "walk_steps_per_pt": del_res.walk_steps / actual_n,
                "incircle_per_pt": del_res.incircle_tests / actual_n,
                "peak_memory_kb": mem_kb,
            }
        )
        records["Voronoi Dual Extraction"].append(
            {
                "n": actual_n,
                "total_time_s": vor_res.build_time_s,
                "edges_considered": len(del_res.all_triangles),
                "area_err_pct": area_err,
            }
        )
        records["Full Pipeline (Delaunay + Voronoi + EMST)"].append(
            {
                "n": actual_n,
                "total_time_s": mst_res.total_time_s + vor_res.build_time_s,
                "edges_considered": mst_res.edges_considered,
            }
        )

        ms = f" | mem={mem_kb:,.0f} KB" if mem_kb is not None else ""
        print(
            f"    Delaunay + Kruskal (EMST)  : total={mst_res.total_time_s:7.4f}s "
            f"(Del={mst_res.prep_time_s:6.4f}s, Krusk={mst_res.mst_time_s:6.4f}s) "
            f"| edges={mst_res.edges_considered:10,d} | walk={del_res.walk_steps/actual_n:.2f}/pt{ms}"
        )
        print(
            f"    Voronoi Dual (clipped)     : total={vor_res.build_time_s:7.4f}s "
            f"| area_err={area_err:.2e}%"
        )

    # Power-law scaling fits
    fits: dict[str, dict[str, float]] = {}
    for name, rows in records.items():
        fit_rows = rows if len(rows) <= 4 else rows[2:]
        xs = [r["n"] for r in fit_rows]
        ts = [r["total_time_s"] for r in fit_rows]
        es = [float(r["edges_considered"]) for r in fit_rows]
        p_t, c_t = fit_power_law(xs, ts)
        p_e, c_e = fit_power_law(xs, es)
        fits[name] = {
            "time_exponent": p_t,
            "time_coeff": c_t,
            "edge_exponent": p_e,
            "edge_coeff": c_e,
        }

    # Extrapolate Prim and Kruskal to N = 50,000
    prim_last = records["Naive Prim (Complete Graph)"][-1]
    krusk_last = records["Naive Kruskal (Complete Graph)"][-1]
    prim_50k_s = prim_last["total_time_s"] * ((50000 / prim_last["n"]) ** 2)
    krusk_50k_s = krusk_last["total_time_s"] * (
        ((50000 / krusk_last["n"]) ** 2) * (math.log2(50000) / math.log2(krusk_last["n"]))
    )

    print("\n  Empirical Scaling Exponents (T(N) ~ c * N^p):")
    for name, f in fits.items():
        print(f"    {name:42s}: time ~ N^{f['time_exponent']:.2f} | edges ~ N^{f['edge_exponent']:.2f}")
    print(
        f"  Extrapolated to N=50,000: Naive Prim ~ {prim_50k_s:.1f}s ({prim_50k_s/60:.1f} min) | "
        f"Naive Kruskal ~ {krusk_50k_s:.1f}s ({krusk_50k_s/60:.1f} min)"
    )

    return {
        "sizes": sizes,
        "records": records,
        "power_law_fits": fits,
        "extrapolations_50k": {
            "naive_prim_s": prim_50k_s,
            "naive_kruskal_s": krusk_50k_s,
        },
    }


def run_perseus_science_analysis(galaxies: list[Source]) -> dict[str, Any]:
    """Run Voronoi density & MST cosmic filament analysis on Perseus bright galaxies.

    Uses the brightest galaxies (mag_auto <= 21.5, class_star <= 0.2) — these
    trace the physical Perseus cluster members (Abell 426, z = 0.0179) rather
    than faint distant background galaxies at z > 1, making both the cluster
    core (NGC 1275) and cosmic filaments dramatically clearer!
    """
    print("\n=== 3. Perseus Galaxy Cluster Spatial Graph Analysis (Abell 426) ===")
    bright_gals = [s for s in galaxies if s.mag <= 21.5]
    # Also ensure a clean showcase size for crisp polygon rendering (brightest ~4,500)
    print(f"  Total VIS galaxies (class_star <= 0.2): {len(galaxies):,}")
    print(f"  Bright Perseus galaxy sample (mag_auto <= 21.5): {len(bright_gals):,}")

    pts, (ra0, dec0), bounds = project_gnomonic(bright_gals)
    n = len(pts)

    mst_res, del_res = emst_delaunay_kruskal(pts)
    vor_res = build_voronoi_from_delaunay(del_res, bounds)

    # Edge-length statistics & MST pruning at l_cut = 0.7 * mean_edge
    edge_lens = [w for _, _, w in mst_res.edges]
    mean_len = statistics.mean(edge_lens)
    med_len = statistics.median(edge_lens)
    std_len = statistics.stdev(edge_lens)

    # Compare multiple pruning cutoffs
    cutoff_sweep = []
    for mult in (0.5, 0.7, 0.85, 1.0):
        cl = extract_mst_clusters(n, mst_res.edges, length_cutoff_arcsec=mult * mean_len, min_group_size=15)
        cutoff_sweep.append(
            {
                "multiplier": mult,
                "cutoff_arcsec": mult * mean_len,
                "kept_edges": cl["kept_edge_count"],
                "significant_groups": cl["significant_group_count"],
                "members_in_groups": cl["members_in_significant_groups"],
                "largest_group_size": cl["largest_group_size"],
            }
        )

    primary_cut = 0.7 * mean_len
    clusters = extract_mst_clusters(n, mst_res.edges, length_cutoff_arcsec=primary_cut, min_group_size=15)

    # Map each galaxy to its MST cluster rank (0 = largest, -1 = background/field)
    cluster_id_of = [-1] * n
    for cid, members in enumerate(clusters["significant_groups"]):
        for m in members:
            cluster_id_of[m] = cid

    # Compare Voronoi local density: MST-grouped galaxies vs. field galaxies
    grouped_dens = [vor_res.densities_per_arcmin2[i] for i in range(n) if cluster_id_of[i] >= 0]
    field_dens = [vor_res.densities_per_arcmin2[i] for i in range(n) if cluster_id_of[i] == -1]

    # Identify top 5 densest MST subclusters (centroids & mean Voronoi density)
    top_groups = []
    for cid, members in enumerate(clusters["significant_groups"][:8]):
        mean_ra = sum(pts[i].ra for i in members) / len(members)
        mean_dec = sum(pts[i].dec for i in members) / len(members)
        mean_x = sum(pts[i].x for i in members) / len(members)
        mean_y = sum(pts[i].y for i in members) / len(members)
        med_d = statistics.median(vor_res.densities_per_arcmin2[i] for i in members)
        top_groups.append(
            {
                "group_rank": cid + 1,
                "size": len(members),
                "centroid_ra": mean_ra,
                "centroid_dec": mean_dec,
                "centroid_x": mean_x,
                "centroid_y": mean_y,
                "median_voronoi_density": med_d,
            }
        )

    # Also locate peak Voronoi density region (smoothed over each site + its Delaunay neighbors)
    del_adj: list[list[int]] = [[] for _ in range(n)]
    for u, v, _ in del_res.edges:
        del_adj[u].append(v)
        del_adj[v].append(u)

    smoothed_dens = []
    for i in range(n):
        nbrs = del_adj[i]
        # Total area of site i + its immediate Voronoi neighbors (1-ring)
        ring_area = vor_res.areas_arcsec2[i] + sum(vor_res.areas_arcsec2[j] for j in nbrs)
        ring_dens = (1 + len(nbrs)) * 3600.0 / ring_area if ring_area > 0 else 0.0
        smoothed_dens.append(ring_dens)

    peak_idx = max(range(n), key=lambda i: smoothed_dens[i])
    peak_pt = pts[peak_idx]

    # Save CSV of per-galaxy Voronoi & MST metrics
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, "perseus_voronoi_mst_galaxies.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "source_id",
                "ra_deg",
                "dec_deg",
                "x_arcsec",
                "y_arcsec",
                "mag_vis",
                "voronoi_area_arcsec2",
                "voronoi_density_per_arcmin2",
                "voronoi_1ring_density_per_arcmin2",
                "mst_group_id",
            ]
        )
        for i, p in enumerate(pts):
            w.writerow(
                [
                    p.source_id,
                    f"{p.ra:.7f}",
                    f"{p.dec:.7f}",
                    f"{p.x:.4f}",
                    f"{p.y:.4f}",
                    f"{p.mag:.4f}",
                    f"{vor_res.areas_arcsec2[i]:.4f}",
                    f"{vor_res.densities_per_arcmin2[i]:.4f}",
                    f"{smoothed_dens[i]:.4f}",
                    cluster_id_of[i],
                ]
            )

    print(
        f"  Built Delaunay ({len(del_res.edges):,} edges in {del_res.build_time_s:.3f}s) + "
        f"Voronoi ({vor_res.build_time_s:.3f}s) + EMST ({mst_res.mst_time_s:.3f}s)"
    )
    print(
        f"  MST edge lengths: mean={mean_len:.2f}\", median={med_len:.2f}\", std={std_len:.2f}\" | "
        f"Total tree length={mst_res.total_weight_arcsec / 3600.0:.2f} deg"
    )
    print(
        f"  Pruned MST (l_cut={primary_cut:.2f}\"): {clusters['significant_group_count']} galaxy groups "
        f"(>=15 members), largest group = {clusters['largest_group_size']} galaxies"
    )
    print(
        f"  Voronoi density contrast: MST-group median = {statistics.median(grouped_dens):.2f} vs "
        f"field median = {statistics.median(field_dens):.2f} gal/arcmin^2 "
        f"({statistics.median(grouped_dens) / statistics.median(field_dens):.2f}x overdensity)"
    )
    print(
        f"  Peak 1-ring Voronoi overdensity at RA={peak_pt.ra:.4f} deg, Dec={peak_pt.dec:.4f} deg "
        f"(density={smoothed_dens[peak_idx]:.2f} gal/arcmin^2)"
    )

    # Compact visual payload for pure-Python SVG maps
    # Round polygon coordinates to 1 decimal place to keep JSON lightweight
    vis_cells = [
        {
            "poly": [[round(px, 1), round(py, 1)] for px, py in vor_res.cells[i]],
            "log_dens": round(math.log10(max(1e-3, smoothed_dens[i])), 4),
            "raw_dens": round(vor_res.densities_per_arcmin2[i], 3),
        }
        for i in range(n)
    ]
    vis_pts = [[round(p.x, 1), round(p.y, 1), cluster_id_of[i]] for i, p in enumerate(pts)]
    vis_mst_edges = [[u, v, round(w, 2)] for u, v, w in mst_res.edges]

    return {
        "n_galaxies": n,
        "mag_limit": 21.5,
        "center_ra_dec": [ra0, dec0],
        "bounds_arcsec": list(bounds),
        "delaunay_time_s": del_res.build_time_s,
        "voronoi_time_s": vor_res.build_time_s,
        "mst_time_s": mst_res.mst_time_s,
        "delaunay_edge_count": len(del_res.edges),
        "mst_total_weight_arcsec": mst_res.total_weight_arcsec,
        "mst_mean_edge_arcsec": mean_len,
        "mst_median_edge_arcsec": med_len,
        "mst_std_edge_arcsec": std_len,
        "mst_topology": clusters["mst_topology"],
        "primary_cutoff_arcsec": primary_cut,
        "significant_group_count": clusters["significant_group_count"],
        "largest_group_size": clusters["largest_group_size"],
        "members_in_significant_groups": clusters["members_in_significant_groups"],
        "cutoff_sweep": cutoff_sweep,
        "top_groups": top_groups,
        "voronoi_median_all": statistics.median(vor_res.densities_per_arcmin2),
        "voronoi_median_grouped": statistics.median(grouped_dens),
        "voronoi_median_field": statistics.median(field_dens),
        "voronoi_density_ratio": statistics.median(grouped_dens) / statistics.median(field_dens),
        "peak_overdensity": {
            "ra_deg": peak_pt.ra,
            "dec_deg": peak_pt.dec,
            "x_arcsec": peak_pt.x,
            "y_arcsec": peak_pt.y,
            "density_1ring": smoothed_dens[peak_idx],
        },
        "output_csv": out_csv,
        "viz": {
            "cells": vis_cells,
            "points": vis_pts,
            "mst_edges": vis_mst_edges,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Euclid ERO Perseus VIS catalog (galaxies: class_star <= 0.2)...")
    vis = load_catalog(VIS_CSV, default_band="VIS")
    galaxies = [s for s in vis if s.class_star <= 0.2]
    print(f"Loaded {len(vis):,} VIS sources -> {len(galaxies):,} galaxies (class_star <= 0.2) in {time.perf_counter() - t0:.2f}s")

    verification = verify_geometry_and_mst(galaxies)
    scaling = run_graph_scaling(galaxies)
    science = run_perseus_science_analysis(galaxies)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_json = os.path.join(RESULTS_DIR, "graph_benchmark_results.json")
    payload = {
        "total_vis_sources": len(vis),
        "total_galaxies": len(galaxies),
        "verification": verification,
        "scaling": scaling,
        "science": science,
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    print(f"\nSaved spatial graph benchmark results to {out_json} (elapsed: {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
