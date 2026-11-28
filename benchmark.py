"""Comprehensive verification, scaling benchmarks, and full-catalog cross-match
for the NOIRLab Euclid ERO Perseus Cluster dataset.

Uses only Python's standard library. Outputs structured metrics to
`results/benchmark_results.json` and the matched VIS x NISP-H catalog to
`results/perseus_vis_nisp_h_matched.csv`.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import time
from typing import Any

from algorithms import (
    MatchResult,
    brute_force_match,
    healpix_hash_join_match,
    kdtree_match,
    plane_sweep_match,
    spatial_hash_grid_match,
)
from catalog_io import Source, haversine_arcsec, load_catalog, sample_catalog

VIS_CSV = "euclid_ero_perseus_vis_filtered.csv"
NISP_CSV = "euclid_ero_perseus_nisp_filtered.csv"
RESULTS_DIR = "results"


def fit_power_law(xs: list[int], ys: list[float]) -> tuple[float, float]:
    """Fit y = c * x^p in log-log space using ordinary least squares.

    Returns (exponent_p, coefficient_c).
    """
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pts) < 2:
        return 0.0, 0.0
    mean_x = sum(x for x, _ in pts) / len(pts)
    mean_y = sum(y for _, y in pts) / len(pts)
    num = sum((x - mean_x) * (y - mean_y) for x, y in pts)
    den = sum((x - mean_x) ** 2 for x, _ in pts)
    p = num / den if den > 0 else 0.0
    c = math.exp(mean_y - p * mean_x)
    return p, c


def verify_exactness(
    vis: list[Source],
    nisp_h: list[Source],
    n_test: int = 3000,
    radii: tuple[float, ...] = (1.0, 2.0),
) -> list[dict[str, Any]]:
    """Verify exact equivalence against Brute Force and Haversine formula."""
    print("\n=== 1. Correctness & Exactness Verification ===")
    q_sub = sample_catalog(vis, n_test, seed=101)
    r_sub = sample_catalog(nisp_h, n_test, seed=202)
    q_by_id = {s.source_id: s for s in q_sub}
    r_by_id = {s.source_id: s for s in r_sub}

    report: list[dict[str, Any]] = []
    for radius in radii:
        bf = brute_force_match(q_sub, r_sub, radius)
        exact_algos = [
            plane_sweep_match(q_sub, r_sub, radius),
            kdtree_match(q_sub, r_sub, radius),
            spatial_hash_grid_match(q_sub, r_sub, radius),
        ]
        hp = healpix_hash_join_match(q_sub, r_sub, radius)

        # Verify chord distance vs Haversine formula on all brute-force matches
        max_hav_err = 0.0
        for qid, (rid, sep_chord) in bf.matches.items():
            qs = q_by_id[qid]
            rs = r_by_id[rid]
            sep_hav = haversine_arcsec(qs.ra, qs.dec, rs.ra, rs.dec)
            max_hav_err = max(max_hav_err, abs(sep_chord - sep_hav))

        algo_checks = {}
        for res in exact_algos:
            same_keys = set(res.matches.keys()) == set(bf.matches.keys())
            id_mismatches = 0
            max_sep_diff = 0.0
            if same_keys:
                for qid, (bf_rid, bf_sep) in bf.matches.items():
                    rid, sep = res.matches[qid]
                    if rid != bf_rid:
                        id_mismatches += 1
                    max_sep_diff = max(max_sep_diff, abs(sep - bf_sep))
            exact = same_keys and id_mismatches == 0 and max_sep_diff < 1e-9
            assert exact, (
                f"EXACTNESS FAILURE for {res.algorithm} at r={radius}\": "
                f"same_keys={same_keys}, id_mismatches={id_mismatches}, max_sep_diff={max_sep_diff}"
            )
            algo_checks[res.algorithm] = {
                "exact": exact,
                "matches": res.match_count,
                "max_sep_diff_arcsec": max_sep_diff,
            }

        # Measure HEALPix boundary-miss rate against brute force
        bf_keys = set(bf.matches.keys())
        hp_keys = set(hp.matches.keys())
        missed = len(bf_keys - hp_keys)
        wrong_neighbor = sum(
            1 for qid in (bf_keys & hp_keys) if bf.matches[qid][0] != hp.matches[qid][0]
        )
        recall = (len(bf_keys) - missed - wrong_neighbor) / len(bf_keys) if bf_keys else 1.0

        print(
            f"  r={radius:.1f}\" (N=M={n_test}): Brute Force found {bf.match_count} matches | "
            f"All 3 exact spatial algorithms 100% IDENTICAL (max Haversine diff={max_hav_err:.2e}\")"
        )
        print(
            f"    HEALPix nest4096 exact-key join: {hp.match_count} matches, "
            f"missed={missed}, wrong_neighbor={wrong_neighbor}, recall={recall * 100:.2f}%"
        )
        report.append(
            {
                "n_test": n_test,
                "radius_arcsec": radius,
                "brute_force_matches": bf.match_count,
                "max_haversine_err_arcsec": max_hav_err,
                "exact_algorithms": algo_checks,
                "healpix_recall": recall,
                "healpix_missed": missed,
                "healpix_wrong_neighbor": wrong_neighbor,
            }
        )
    return report


def run_scaling_benchmark(
    vis: list[Source],
    nisp_h: list[Source],
    radius_arcsec: float = 1.0,
) -> dict[str, Any]:
    """Benchmark build time, query time, operations, and memory across N = M."""
    print(f"\n=== 2. Empirical Scaling Benchmark (N = M, r = {radius_arcsec}\") ===")
    max_n = min(len(vis), len(nisp_h))
    sizes = [500, 1000, 2000, 4000, 10000, 25000, 50000, 100000, max_n]
    bf_max_n = 4000
    memory_sizes = {10000, 50000, max_n}

    algos = [
        ("Brute Force", brute_force_match, bf_max_n),
        ("Plane Sweep (Dec Sort + Bisect)", plane_sweep_match, max_n),
        ("3D KD-Tree", kdtree_match, max_n),
        ("Spatial Hash Grid (3x3)", spatial_hash_grid_match, max_n),
        ("HEALPix Hash Join (nest4096)", healpix_hash_join_match, max_n),
    ]

    records: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in algos}

    for n in sizes:
        q_sub = sample_catalog(vis, n, seed=42)
        r_sub = sample_catalog(nisp_h, n, seed=99)
        print(f"\n  --- N = M = {n:,} ---")
        for name, fn, cap in algos:
            if n > cap:
                continue
            res: MatchResult = fn(q_sub, r_sub, radius_arcsec, track_memory=False)
            # Measure memory in a separate run at key sizes so tracemalloc
            # instrumentation never biases wall-clock timings.
            peak_kb = None
            if n in memory_sizes or (name == "Brute Force" and n == bf_max_n):
                mem_res = fn(q_sub, r_sub, radius_arcsec, track_memory=True)
                peak_kb = round(mem_res.peak_memory_kb, 1)

            rec = {
                "n": n,
                "build_time_s": res.build_time_s,
                "query_time_s": res.query_time_s,
                "total_time_s": res.total_time_s,
                "distance_evals": res.distance_evals,
                "evals_per_query": res.distance_evals / n,
                "matches": res.match_count,
                "peak_memory_kb": peak_kb,
            }
            records[name].append(rec)
            mem_str = f" | mem={peak_kb:,.0f} KB" if peak_kb is not None else ""
            print(
                f"    {name:32s}: total={res.total_time_s:7.4f}s "
                f"(build={res.build_time_s:6.4f}s, query={res.query_time_s:6.4f}s) | "
                f"evals={res.distance_evals:11,d} ({res.distance_evals / n:7.1f}/q) | "
                f"matches={res.match_count:6,d}{mem_str}"
            )

    # Fit empirical growth exponents p (T(N) ~ c * N^p) on upper scaling regime
    fits: dict[str, dict[str, float]] = {}
    for name, rows in records.items():
        # Use upper points where overhead is dominated by asymptotic term
        fit_rows = rows if len(rows) <= 4 else rows[3:]
        xs = [r["n"] for r in fit_rows]
        ts = [r["total_time_s"] for r in fit_rows]
        es = [float(r["distance_evals"]) for r in fit_rows]
        p_time, c_time = fit_power_law(xs, ts)
        p_eval, c_eval = fit_power_law(xs, es)
        fits[name] = {
            "time_exponent": p_time,
            "time_coeff": c_time,
            "eval_exponent": p_eval,
            "eval_coeff": c_eval,
        }

    # Extrapolate Brute Force runtime to max_n and full 500k x 177k catalog
    bf_rows = records["Brute Force"]
    bf_last = bf_rows[-1]
    sec_per_eval = bf_last["query_time_s"] / bf_last["distance_evals"]
    bf_est_max_n_s = sec_per_eval * (max_n * max_n)
    bf_est_full_s = sec_per_eval * (len(vis) * len(nisp_h))

    print("\n  Empirical Scaling Exponents (T(N) ~ c * N^p):")
    for name, f in fits.items():
        print(
            f"    {name:32s}: time ~ N^{f['time_exponent']:.2f} | "
            f"distance_evals ~ N^{f['eval_exponent']:.2f}"
        )
    print(
        f"  Brute Force Extrapolation ({sec_per_eval * 1e9:.1f} ns/pair): "
        f"N=M={max_n:,} -> ~{bf_est_max_n_s / 3600:.2f} hours | "
        f"Full 500k x 177k -> ~{bf_est_full_s / 3600:.2f} hours"
    )

    return {
        "radius_arcsec": radius_arcsec,
        "sizes": sizes,
        "records": records,
        "power_law_fits": fits,
        "brute_force_extrapolation": {
            "sec_per_eval": sec_per_eval,
            "est_max_n_equal_s": bf_est_max_n_s,
            "est_full_catalog_s": bf_est_full_s,
        },
    }


def run_radius_sensitivity(
    vis: list[Source],
    nisp_h: list[Source],
    n: int = 50000,
) -> dict[str, Any]:
    """Measure runtime, operations, and HEALPix recall across search radii."""
    print(f"\n=== 3. Radius Sensitivity Benchmark (N = M = {n:,}) ===")
    radii = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    q_sub = sample_catalog(vis, n, seed=42)
    r_sub = sample_catalog(nisp_h, n, seed=99)

    algos = [
        ("Plane Sweep (Dec Sort + Bisect)", plane_sweep_match),
        ("3D KD-Tree", kdtree_match),
        ("Spatial Hash Grid (3x3)", spatial_hash_grid_match),
        ("HEALPix Hash Join (nest4096)", healpix_hash_join_match),
    ]
    rows: list[dict[str, Any]] = []

    for r in radii:
        entry: dict[str, Any] = {"radius_arcsec": r, "algorithms": {}}
        exact_matches: dict[int, tuple[int, float]] | None = None
        for name, fn in algos:
            res = fn(q_sub, r_sub, r)
            if name == "Spatial Hash Grid (3x3)":
                exact_matches = res.matches
            entry["algorithms"][name] = {
                "build_time_s": res.build_time_s,
                "query_time_s": res.query_time_s,
                "total_time_s": res.total_time_s,
                "distance_evals": res.distance_evals,
                "matches": res.match_count,
            }
            if name == "HEALPix Hash Join (nest4096)" and exact_matches is not None:
                missed = len(set(exact_matches.keys()) - set(res.matches.keys()))
                wrong = sum(
                    1
                    for qid in (set(exact_matches.keys()) & set(res.matches.keys()))
                    if exact_matches[qid][0] != res.matches[qid][0]
                )
                recall = (
                    (len(exact_matches) - missed - wrong) / len(exact_matches)
                    if exact_matches
                    else 1.0
                )
                entry["healpix_recall"] = recall
                entry["healpix_boundary_loss_pct"] = (1.0 - recall) * 100.0
                entry["healpix_missed"] = missed
                entry["healpix_wrong"] = wrong

        rows.append(entry)
        a = entry["algorithms"]
        print(
            f"  r={r:5.2f}\": Grid={a['Spatial Hash Grid (3x3)']['total_time_s']:.3f}s | "
            f"KD-Tree={a['3D KD-Tree']['total_time_s']:.3f}s | "
            f"Sweep={a['Plane Sweep (Dec Sort + Bisect)']['total_time_s']:.3f}s | "
            f"HEALPix={a['HEALPix Hash Join (nest4096)']['total_time_s']:.3f}s "
            f"(loss={entry['healpix_boundary_loss_pct']:.2f}%)"
        )

    return {"n": n, "radii": radii, "rows": rows}


def run_full_catalog_match(
    vis: list[Source],
    nisp_h: list[Source],
    nisp_j: list[Source],
    nisp_y: list[Source],
    radius_arcsec: float = 1.0,
) -> dict[str, Any]:
    """Run full-scale 500k VIS x NISP cross-match and compute Perseus science stats."""
    print(f"\n=== 4. Full-Catalog Euclid Perseus Cross-Match (r = {radius_arcsec}\") ===")
    print(f"  VIS: {len(vis):,} | NISP-H: {len(nisp_h):,} | NISP-J: {len(nisp_j):,} | NISP-Y: {len(nisp_y):,}")

    # Benchmark all 4 scalable algorithms on full 500k VIS x 177k NISP-H
    full_bench: dict[str, dict[str, Any]] = {}
    grid_res: MatchResult | None = None
    for name, fn in [
        ("Plane Sweep (Dec Sort + Bisect)", plane_sweep_match),
        ("3D KD-Tree", kdtree_match),
        ("Spatial Hash Grid (3x3)", spatial_hash_grid_match),
        ("HEALPix Hash Join (nest4096)", healpix_hash_join_match),
    ]:
        res = fn(vis, nisp_h, radius_arcsec)
        if name == "Spatial Hash Grid (3x3)":
            grid_res = res
        full_bench[name] = {
            "build_time_s": res.build_time_s,
            "query_time_s": res.query_time_s,
            "total_time_s": res.total_time_s,
            "distance_evals": res.distance_evals,
            "matches": res.match_count,
        }
        print(
            f"  [VIS x NISP-H] {name:32s}: total={res.total_time_s:6.3f}s "
            f"(build={res.build_time_s:5.3f}s, query={res.query_time_s:5.3f}s) | "
            f"evals={res.distance_evals:11,d} | matches={res.match_count:6,d}"
        )

    assert grid_res is not None
    # Verify KD-Tree and Plane Sweep matched the exact same count as Grid
    assert full_bench["3D KD-Tree"]["matches"] == grid_res.match_count
    assert full_bench["Plane Sweep (Dec Sort + Bisect)"]["matches"] == grid_res.match_count

    # Also cross-match VIS against NISP-J and NISP-Y using Spatial Hash Grid
    j_res = spatial_hash_grid_match(vis, nisp_j, radius_arcsec)
    y_res = spatial_hash_grid_match(vis, nisp_y, radius_arcsec)
    print(
        f"  [VIS x NISP-J] Spatial Hash Grid: total={j_res.total_time_s:.3f}s | matches={j_res.match_count:,}"
    )
    print(
        f"  [VIS x NISP-Y] Spatial Hash Grid: total={y_res.total_time_s:.3f}s | matches={y_res.match_count:,}"
    )

    # Export matched VIS x NISP-H catalog & compute astrophysical summary
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, "perseus_vis_nisp_h_matched.csv")
    vis_by_id = {s.source_id: s for s in vis}
    h_by_id = {s.source_id: s for s in nisp_h}

    seps: list[float] = []
    star_colors: list[float] = []
    galaxy_colors: list[float] = []
    cmd_points_stars: list[tuple[float, float]] = []
    cmd_points_galaxies: list[tuple[float, float]] = []

    # 2D sky density grid (60 x 50 bins) for Perseus sky map
    ra_min = min(s.ra for s in vis)
    ra_max = max(s.ra for s in vis)
    dec_min = min(s.dec for s in vis)
    dec_max = max(s.dec for s in vis)
    nx_bins, ny_bins = 60, 50
    sky_grid = [[0] * nx_bins for _ in range(ny_bins)]

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "vis_id",
                "nisp_h_id",
                "ra_vis",
                "dec_vis",
                "sep_arcsec",
                "mag_vis",
                "mag_h",
                "color_vis_minus_h",
                "class_star_vis",
                "class_star_h",
            ]
        )
        for vis_id, (h_id, sep) in grid_res.matches.items():
            vs = vis_by_id[vis_id]
            hs = h_by_id[h_id]
            color = vs.mag - hs.mag
            seps.append(sep)
            writer.writerow(
                [
                    vis_id,
                    h_id,
                    f"{vs.ra:.7f}",
                    f"{vs.dec:.7f}",
                    f"{sep:.6f}",
                    f"{vs.mag:.4f}",
                    f"{hs.mag:.4f}",
                    f"{color:.4f}",
                    f"{vs.class_star:.3f}",
                    f"{hs.class_star:.3f}",
                ]
            )
            bx = min(nx_bins - 1, int((vs.ra - ra_min) / (ra_max - ra_min + 1e-12) * nx_bins))
            by = min(ny_bins - 1, int((vs.dec - dec_min) / (dec_max - dec_min + 1e-12) * ny_bins))
            sky_grid[by][bx] += 1

            if -1.5 <= color <= 6.0 and 13.0 <= hs.mag <= 24.5:
                if vs.class_star >= 0.8:
                    star_colors.append(color)
                    cmd_points_stars.append((hs.mag, color))
                elif vs.class_star <= 0.2:
                    galaxy_colors.append(color)
                    cmd_points_galaxies.append((hs.mag, color))

    seps.sort()
    n_sep = len(seps)
    med_sep = seps[n_sep // 2] if n_sep else 0.0
    p95_sep = seps[int(0.95 * (n_sep - 1))] if n_sep else 0.0
    mean_sep = sum(seps) / n_sep if n_sep else 0.0

    # Separation histogram (20 bins across [0, radius_arcsec])
    n_hist = 20
    sep_hist = [0] * n_hist
    for s in seps:
        idx = min(n_hist - 1, int(s / radius_arcsec * n_hist))
        sep_hist[idx] += 1

    # Subsample CMD points deterministically for crisp SVG plotting
    import random

    rng = random.Random(7)
    cmd_stars_sample = rng.sample(cmd_points_stars, min(4000, len(cmd_points_stars)))
    cmd_galaxies_sample = rng.sample(cmd_points_galaxies, min(6000, len(cmd_points_galaxies)))

    # 3-band overlap (sources matched in H, J, and Y)
    all_three = len(set(grid_res.matches.keys()) & set(j_res.matches.keys()) & set(y_res.matches.keys()))

    science = {
        "output_csv": out_csv,
        "vis_count": len(vis),
        "nisp_h_count": len(nisp_h),
        "nisp_j_count": len(nisp_j),
        "nisp_y_count": len(nisp_y),
        "matched_vis_h": grid_res.match_count,
        "matched_vis_j": j_res.match_count,
        "matched_vis_y": y_res.match_count,
        "matched_all_3_nisp_bands": all_three,
        "match_rate_of_nisp_h_pct": 100.0 * grid_res.match_count / len(nisp_h),
        "match_rate_of_vis_pct": 100.0 * grid_res.match_count / len(vis),
        "sep_median_arcsec": med_sep,
        "sep_mean_arcsec": mean_sep,
        "sep_p95_arcsec": p95_sep,
        "sep_histogram": sep_hist,
        "star_count": len(star_colors),
        "galaxy_count": len(galaxy_colors),
        "star_median_color_vis_h": statistics.median(star_colors) if star_colors else 0.0,
        "galaxy_median_color_vis_h": statistics.median(galaxy_colors) if galaxy_colors else 0.0,
        "sky_bounds": {"ra_min": ra_min, "ra_max": ra_max, "dec_min": dec_min, "dec_max": dec_max},
        "sky_density_grid": sky_grid,
        "cmd_stars_sample": cmd_stars_sample,
        "cmd_galaxies_sample": cmd_galaxies_sample,
    }

    print(
        f"  Science summary: {grid_res.match_count:,} VIS-H matches "
        f"({science['match_rate_of_nisp_h_pct']:.1f}% of NISP-H), "
        f"{all_three:,} matched across all 3 NISP bands (Y+J+H)"
    )
    print(
        f"  Astrometry: median sep={med_sep:.4f}\", p95={p95_sep:.4f}\" | "
        f"Median (VIS - H) color: stars={science['star_median_color_vis_h']:.2f}, "
        f"galaxies={science['galaxy_median_color_vis_h']:.2f}"
    )

    return {
        "radius_arcsec": radius_arcsec,
        "full_vis_nisp_h_benchmarks": full_bench,
        "vis_nisp_j_time_s": j_res.total_time_s,
        "vis_nisp_y_time_s": y_res.total_time_s,
        "science": science,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("Loading Euclid ERO Perseus catalogs from CSV...")
    vis = load_catalog(VIS_CSV, default_band="VIS")
    nisp_h = load_catalog(NISP_CSV, band_filter="H")
    nisp_j = load_catalog(NISP_CSV, band_filter="J")
    nisp_y = load_catalog(NISP_CSV, band_filter="Y")
    load_s = time.perf_counter() - t_start
    print(
        f"Loaded 1,000,000 rows in {load_s:.2f}s "
        f"(VIS={len(vis):,}, H={len(nisp_h):,}, J={len(nisp_j):,}, Y={len(nisp_y):,})"
    )

    verification = verify_exactness(vis, nisp_h, n_test=3000, radii=(1.0, 2.0))
    scaling = run_scaling_benchmark(vis, nisp_h, radius_arcsec=1.0)
    radius_sens = run_radius_sensitivity(vis, nisp_h, n=50000)
    full_match = run_full_catalog_match(vis, nisp_h, nisp_j, nisp_y, radius_arcsec=1.0)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_json = os.path.join(RESULTS_DIR, "benchmark_results.json")
    payload = {
        "load_time_s": load_s,
        "verification": verification,
        "scaling": scaling,
        "radius_sensitivity": radius_sens,
        "full_catalog": full_match,
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved all benchmark results to {out_json} (total elapsed: {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
