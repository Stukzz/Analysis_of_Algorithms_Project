# 🌌 Spatial Graph Analysis of the Perseus Galaxy Cluster
**Analysis of Algorithms Project**

**Presentation:** [Open the Google Slides deck](https://docs.google.com/presentation/d/1jHDAlhr2jALjgMXeEAjFnXnx52m2ayGfmEaygD_rbEA/edit) (sign in with a Google account that has access).

## 📌 Motivation
Modern astronomical surveys generate massive, high-dimensional datasets that require scalable computational solutions. This project explores the algorithmic challenges of processing large-scale **astronomical** data—specifically focusing on spatial partitioning, geometric graph construction, and catalog cross-matching across **1,000,000+ Euclid ERO celestial records** of the **Perseus Galaxy Cluster (Abell 426)**

---

## 🧮 Algorithmic Architecture

### Part I — Spatial Graph Analysis (Core Project: `spatial_graphs.py`, `benchmark_graphs.py`)
Over tangent-plane (gnomonic) projected J2000 coordinates (`alpha_j2000`, `delta_j2000` $\to$ arcseconds $(x, y)$), we exploit the fundamental duality of computational geometry:

$$\text{EMST}(P) \subseteq \text{Delaunay}(P) \;\Longleftrightarrow\; \text{Voronoi}(P)$$

1. **Delaunay Triangulation — Expected $O(N \log N)$ time, $O(N)$ space:**  
   Implemented from scratch via spatially-sorted (2D snake order) incremental Bowyer–Watson with triangle-neighbor adjacency walking ($\approx 3.1 - 5.5$ hops/point) and a star-cavity robustness guard. Sparsifies the $\binom{N}{2} = \Theta(N^2)$ complete Euclidean graph down to at most $3N - 6 = O(N)$ edges (**8,334× fewer edges at $N = 50{,}000$**).
2. **Exact Voronoi Tessellation — $O(N)$ dual extraction:**  
   Extracts the geometric dual directly from Delaunay circumcenters, clips every convex cell against the Perseus survey bounding box via Sutherland–Hodgman polygon clipping (verified to **$10^{-12}\%$ area conservation**), and computes exact cell areas via the Shoelace formula to measure non-parametric local environmental density ($\Sigma_i = 1 / A_i$).
3. **Euclidean Minimum Spanning Tree (EMST) — 3 Algorithms Benchmarked:**
   - **Naive Kruskal's (Complete Graph):** $\Theta(N^2 \log N)$ time, $\Theta(N^2)$ space
   - **Naive Prim's (Implicit Complete Graph):** $\Theta(N^2)$ time, $O(N)$ space
   - **Delaunay + Kruskal's (Union-Find with Path Compression & Union by Rank):** **$O(N \log N)$ time, $O(N)$ space** — verified **100% identical** total tree weight to both naive baselines ($< 6 \times 10^{-11}$ arcsec difference).
4. **Cosmic Filament & Subcluster Extraction:**  
   Prunes long MST edges above a critical cutoff $\ell_{\text{cut}} = 0.7 \bar{\ell}$ (Barrow et al. 1985) to isolate dense galaxy groupings from diffuse background galaxies, then cross-validates them against Voronoi local density.

### Part II — Multi-Band Catalog Cross-Matching (`algorithms.py`, `benchmark.py`)
As a companion big-data spatial indexing study matching **500,000 VIS** sources against **500,000 NISP** (`Y`, `J`, `H`) sources within $r = 1.0''$ on the 3D unit sphere, we benchmark 5 algorithms from scratch:
- **Brute Force** ($\Theta(NM)$), **Plane Sweep (Dec Sort + `bisect`)**, **3D KD-Tree** (with dynamic branch-and-bound pruning), **Spatial Hash Grid (3×3)** (exact $\cos\delta_{\max}$-corrected hashing), and **HEALPix (`nest4096`) Exact-Key Hash Join** (quantifying the pixel-boundary recall trade-off). See [`REPORT.md`](REPORT.md) for the full cross-matching study.

---

## 📊 Key Empirical Results

### 1. Spatial Graph Scaling on Perseus Galaxies ($N = 200 \to 50{,}000$, Pure Python)

| Algorithm | Theoretical Time | Theoretical Space | Empirical Time Fit | Time at $N = 2{,}000$ | Time at $N = 50{,}000$ | Peak RAM ($N = 50\text{k}$) |
|---|---|---|---:|---:|---:|---:|
| **Naive Kruskal (Complete)** | $\Theta(N^2 \log N)$ | $\Theta(N^2)$ | $N^{2.38}$ | 1.258 s *(258 MB)* | *~18.7 min (extrap.)* | *~160 GB (OOM)* |
| **Naive Prim (Complete)** | $\Theta(N^2)$ | $O(N)$ | $N^{1.99}$ | 0.283 s | *~3.0 min (extrap.)* | ~7 MB |
| **Delaunay + Kruskal (EMST)** | **$O(N \log N)$** | **$O(N)$** | **$N^{1.06}$** | **0.032 s** | **1.046 s** | **62.3 MB** |
| **Voronoi Dual (Clipped)** | **$O(N)$** | **$O(N)$** | **$N^{1.03}$** | **0.010 s** | **0.258 s** | — |
| **Full Pipeline (Del + Vor + EMST)** | **$O(N \log N)$** | **$O(N)$** | **$N^{1.06}$** | **0.041 s** | **1.304 s** | **62.3 MB** |

- At $N = 50{,}000$ galaxies, **Delaunay + Kruskal's** is **~170× faster than Naive Prim's** and **~1,070× faster than Naive Kruskal's**, while simultaneously producing the exact clipped **Voronoi Tessellation** in an additional **0.258 s**.

![Spatial Graph Runtime Scaling](results/graph_scaling_runtime.svg)
![Graph Edge Sparsification](results/graph_scaling_edges.svg)

---

### 2. Perseus Cluster Astrophysical Findings (`mag_auto <= 21.5`, 5,991 Bright Galaxies)
Running the full Delaunay + Voronoi + EMST pipeline on the 5,991 brightest Perseus galaxies (`class_star <= 0.2`) takes **0.121 seconds** total (`0.089s` Delaunay + `0.025s` Voronoi + `0.007s` EMST):
- **MST Filament Pruning ($\ell_{\text{cut}} = 0.7 \bar{\ell} = 16.01''$):** Isolates **8 dense galaxy groupings** ($\ge 15$ members; largest group = **49 galaxies**).
- **Voronoi vs. MST Cross-Validation:** Galaxies inside pruned MST subclusters exhibit a median Voronoi local density of **86.73 gal/arcmin²** vs. **2.64 gal/arcmin²** for field galaxies — a **32.82× environmental overdensity contrast**.
- **Peak Overdensity Core:** Detected at $\text{RA} = 50.092^\circ, \text{Dec} = 41.640^\circ$ ($\Sigma_{\text{1-ring}} = 791.1\text{ gal/arcmin}^2$).

![Perseus Voronoi Local Density Map](results/perseus_voronoi_density.svg)
![Perseus Euclidean MST Filament Network](results/perseus_mst_filaments.svg)

---

### 3. Companion Study: Full-Catalog VIS × NISP-H Cross-Match (500,000 × 177,406, $r = 1.0''$)

| Algorithm | Total Time | Distance Evals | Exact? | Speedup vs. Brute Force |
|---|---:|---:|:---:|---:|
| Brute Force *(extrapolated)* | ~1.81 hrs | 88.7B | Exact | $1\times$ |
| Plane Sweep (Dec Sort + `bisect`) | 7.651 s | 206,166 | Exact | $850\times$ |
| HEALPix Hash Join (`nest4096`) | 5.056 s | 26.2M | Approx *(-1,039 missed)* | $1{,}287\times$ |
| 3D KD-Tree | 3.088 s | 6.47M | Exact | $2{,}107\times$ |
| **Spatial Hash Grid (3×3)** | **0.709 s** | **256,845** | **Exact** | **$9{,}177\times$** |

Full details and charts are available in [`REPORT.md`](REPORT.md).

---

## 🔭 Dataset Overview & Data Acquisition (NOIRLab Astro Data Lab)
The data is sourced from the **Euclid Space Telescope's Early Release Observations (ERO-10)** targeting the Perseus Galaxy Cluster via the [NOIRLab Astro Data Lab Data Explorer](https://datalab.noirlab.edu/data-explorer?showTable=euclid_ero.perseus_vis):

| Local CSV File | Instrument & Spectral Bands | Rows Used | Key Columns |
|---|---|---:|---|
| `euclid_ero_perseus_vis_filtered.csv` | VIS ($I_E$ optical band) | 500,000 | `number`, `alpha_j2000`, `delta_j2000`, `nest4096`, `htm9`, `mag_auto`, `class_star` |
| `euclid_ero_perseus_nisp_filtered.csv` | NISP ($Y$, $J$, $H$ near-IR bands) | 500,000 | Same + `band` (`H`: 177,406; `J`: 165,467; `Y`: 157,127) |

### NOIRLab SQL Queries (`mag_auto < 90` removes sentinel values)
```sql
-- 1. NISP Catalog Query (all three NIR bands, or add: AND band = 'H')
SELECT
    number, band, alpha_j2000, delta_j2000,
    nest4096, htm9, mag_auto, magerr_auto,
    flux_auto, class_star, spread_model, fwhm_image
FROM euclid_ero.perseus_nisp
WHERE mag_auto < 90;

-- 2. VIS Catalog Query
SELECT
    number, alpha_j2000, delta_j2000,
    nest4096, htm9, mag_auto, magerr_auto,
    flux_auto, class_star, spread_model, fwhm_image
FROM euclid_ero.perseus_vis
WHERE mag_auto < 90;
```

---

## 🚀 How to Run (Zero Dependencies — Python 3.10+)

```bash
# Part I: Spatial Graph Analysis (Delaunay, Voronoi, EMST benchmarks + SVG maps)
python3 benchmark_graphs.py
python3 visualize_graphs.py

# Part II: Multi-Band Catalog Cross-Matching (500k VIS x 500k NISP + SVG charts)
python3 benchmark.py
python3 visualize.py
```

### Repository Layout
```text
├── catalog_io.py             # CSV loader & spherical geometry helpers
├── spatial_graphs.py         # Delaunay, Voronoi, Prim, Kruskal, Delaunay-EMST, MST clustering
├── benchmark_graphs.py       # Verification, scaling benchmarks, Perseus Voronoi & MST analysis
├── visualize_graphs.py       # Pure-Python SVG generator for spatial graph maps & scaling plots
├── algorithms.py             # 5 catalog cross-matching algorithms (Brute Force -> Spatial Hash)
├── benchmark.py              # Cross-matching verification, scaling & full 500k x 500k benchmark
├── visualize.py              # Pure-Python SVG generator for cross-matching & CMD plots
├── REPORT.md                 # Detailed cross-matching algorithmic analysis report
├── README.md                 # Project overview and results
└── results/                  # Generated SVG charts, JSON metrics, and output CSVs
```
