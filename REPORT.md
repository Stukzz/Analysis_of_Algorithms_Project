# Algorithmic Analysis of Astronomical Catalog Cross-Matching on the Euclid ERO Perseus Cluster

**Course:** Analysis of Algorithms  
**Data Source:** NOIRLab Astro Data Lab — Euclid Early Release Observations (ERO) Perseus Galaxy Cluster  
**Implementation:** Pure Python 3.12 standard library only (`csv`, `math`, `bisect`, `collections`, `time`, `tracemalloc`, `json`)

---

## 1. Problem Formulation & Dataset

In observational astrophysics, multi-wavelength science requires **spatial catalog cross-matching**: given a query catalog $A$ of $N$ sky sources and a reference catalog $B$ of $M$ sky sources, find for each source $a \in A$ its nearest angular neighbor $b \in B$ on the celestial sphere within an angular tolerance radius $r$ (here $r = 1.0''$ by default).

### Dataset Summary (NOIRLab Euclid ERO Perseus Cluster)
| Catalog File | Instrument / Band | Rows | Unique Sources | RA (J2000) | Dec (J2000) | `mag_auto` Range |
|---|---|---:|---:|---|---|---|
| `euclid_ero_perseus_vis_filtered.csv` | VIS (Optical $I_E$) | 500,000 | 500,000 | $48.960^\circ - 50.386^\circ$ | $41.071^\circ - 42.221^\circ$ | $9.43 - 27.38$ |
| `euclid_ero_perseus_nisp_filtered.csv` | NISP-H (NIR $H_E$) | 177,406 | 177,406 | $48.962^\circ - 50.385^\circ$ | $41.071^\circ - 42.221^\circ$ | $11.09 - 24.39$ |
| `euclid_ero_perseus_nisp_filtered.csv` | NISP-J (NIR $J_E$) | 165,467 | 165,467 | $48.962^\circ - 50.385^\circ$ | $41.071^\circ - 42.221^\circ$ | — |
| `euclid_ero_perseus_nisp_filtered.csv` | NISP-Y (NIR $Y_E$) | 157,127 | 157,127 | $48.962^\circ - 50.385^\circ$ | $41.071^\circ - 42.221^\circ$ | — |

The Perseus field spans $\approx 1.43^\circ \times 1.15^\circ$ ($\approx 1.23\text{ deg}^2$ on the sphere). Because both CSV files are pre-sorted by brightness (`mag_auto`), scaling experiments use deterministic uniform random samples (`random.Random`) so spatial density scales smoothly with $N$.

### Exact Spherical Metric (3D Unit-Sphere Chord Distance)
Rather than calling trigonometric Haversine functions inside inner loops, each source $(\alpha, \delta)$ is projected once during loading onto the 3D unit sphere:
$$(x, y, z) = (\cos\delta\cos\alpha,\; \cos\delta\sin\alpha,\; \sin\delta)$$
For any two unit vectors $\mathbf{u}, \mathbf{v}$ separated by great-circle angle $\theta$, the squared Euclidean chord distance is:
$$d^2 = \|\mathbf{u} - \mathbf{v}\|^2 = 4 \sin^2\!\left(\frac{\theta}{2}\right)$$
Since $\sin(\theta/2)$ is strictly monotonic on $[0, \pi]$, minimizing $d^2 \le 4\sin^2(r/2)$ is **mathematically equivalent** to minimizing great-circle angular separation—eliminating trig calls from all inner loops and avoiding Right Ascension wrap-around or $\cos\delta$ distortion errors. Verification against the Haversine formula confirms agreement to **$2.35 \times 10^{-11}$ arcsec**.

---

## 2. Algorithms & Theoretical Complexity

All five algorithms are implemented from scratch in [`algorithms.py`](algorithms.py) using only Python's standard library:

| Algorithm | Paradigm | Build Time | Query Time | Space | Exact? |
|---|---|---|---|---|---|
| **1. Brute Force** | Exhaustive nested loop | $O(M)$ | $\Theta(NM)$ | $O(N + M)$ | 100% Exact |
| **2. Plane Sweep (Dec Sort + Bisect)** | Sort + 1D binary search + strip scan | $O(M \log M)$ | $O\!\left(N \log M + N M \frac{2r}{\Delta\delta_{\text{field}}}\right)$ | $O(N + M)$ | 100% Exact |
| **3. 3D KD-Tree** | Balanced spatial BSP tree + dynamic branch-and-bound (`leaf_size=16`) | $O(M \log^2 M)^*$ | $O(N \log M)$ expected | $O(M)$ | 100% Exact |
| **4. Spatial Hash Grid (3×3)** | 2D uniform hashing with $\cos\delta_{\max}$-corrected cell width & 9-cell probe | $O(M)$ expected | $O(N(1 + \rho r^2))$ expected | $O(M)$ | 100% Exact |
| **5. HEALPix Hash Join (`nest4096`)** | Exact-key hash join on NOIRLab's precomputed HEALPix column ($B = 3{,}552$ buckets) | $O(M)$ expected | $O(N M / B)$ | $O(M)$ | **Approx** (boundary misses) |

*\*Note on KD-Tree build:* Splitting via Python's C-implemented Timsort (`list.sort`) at each depth level takes $O(M \log^2 M)$ worst-case work (vs. $O(M \log M)$ with linear-time selection), but has a much smaller constant factor in CPython than a pure-Python Quickselect loop, finishing 177,406 points in $0.49\text{ s}$.

### Exactness Verification
On $N = M = 3{,}000$ at both $r = 1.0''$ and $r = 2.0''$, **Plane Sweep**, **3D KD-Tree**, and **Spatial Hash Grid (3×3)** returned **100.00% identical** matched source IDs and separations compared to **Brute Force** (max separation difference $< 10^{-9}$ arcsec). On the full $500{,}000 \times 177{,}406$ catalog ($r = 1.0''$), all three exact scalable algorithms produced the exact same **197,502** matches.

---

## 3. Empirical Scaling Analysis ($N = M$, $r = 1.0''$)

Charts: [`results/scaling_runtime.svg`](results/scaling_runtime.svg) | [`results/scaling_operations.svg`](results/scaling_operations.svg)

| $N = M$ | Brute Force | Plane Sweep | 3D KD-Tree | Spatial Hash Grid (3×3) | HEALPix Join (`nest4096`) |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.0189 s | 0.0004 s | 0.0014 s | 0.0005 s | 0.0001 s |
| 1,000 | 0.0742 s | 0.0009 s | 0.0029 s | 0.0011 s | 0.0003 s |
| 2,000 | 0.2946 s | 0.0024 s | 0.0066 s | 0.0025 s | 0.0007 s |
| 4,000 | 1.1747 s | 0.0061 s | 0.0154 s | 0.0052 s | 0.0020 s |
| 10,000 | *~7.3 s* | 0.0183 s | 0.0388 s | 0.0183 s | 0.0085 s |
| 25,000 | *~45.8 s* | 0.0716 s | 0.1169 s | 0.0479 s | 0.0338 s |
| 50,000 | *~183 s* | 0.2556 s | 0.3160 s | 0.2271 s | 0.1252 s |
| 100,000 | *~733 s* | 0.9685 s | 0.6881 s | 0.2124 s | 0.5785 s |
| **177,406** | ***~2,309 s (0.64 hr)*** | **3.0445 s** | **1.3938 s** | **0.3650 s** | **1.8617 s** *(338 missed)* |

### Empirical Power-Law Exponents & Peak Memory ($N = M = 177{,}406$)
| Algorithm | Time Scaling ($T \propto N^p$) | Distance Evals ($E \propto N^q$) | Evals / Query at $177\text{k}$ | Peak Memory Delta at $177\text{k}$ |
|---|---:|---:|---:|---:|
| Brute Force | $N^{1.99}$ | $N^{2.00}$ | 177,406.0 | 0.17 MB *(at $N=4\text{k}$)* |
| Plane Sweep (Dec Sort + Bisect) | $N^{1.65}$ | $N^{1.99}$ | 0.41 *(after RA filter)* | 25.8 MB |
| 3D KD-Tree | $N^{1.21}$ | **$N^{0.99}$** | 12.9 | **26.0 MB** |
| Spatial Hash Grid (3×3) | **$N^{1.15}$** | $N^{1.98}$ | **0.51** | 66.5 MB |
| HEALPix Hash Join (`nest4096`) | $N^{1.80}$ | $N^{2.00}$ | 52.4 | **22.1 MB** |

### Key Algorithmic Insights
1. **Why Spatial Hash Grid wins on runtime ($0.365\text{ s}$ at $177\text{k}$), while KD-Tree wins on memory & adaptivity ($26.0\text{ MB}$ vs $66.5\text{ MB}$):**  
   At $r = 1.0''$, the 2D Spatial Hash Grid creates tiny $1'' \times 1.35''$ cells—nearly every non-empty cell holds only $1$ source, so each query inspects on average just **0.51 candidate points**. However, Python's dictionary + per-cell list overhead consumes **2.6× more RAM** than the 3D KD-Tree (`66.5 MB` vs `26.0 MB`). Furthermore, because the KD-Tree partitions adaptively by point count (`leaf_size = 16`), its distance evaluations scale strictly linearly ($E \propto N^{0.99}$, ~13 evals/query regardless of $N$), making it far more robust to highly clustered regions or large radii.
2. **Why Plane Sweep and HEALPix Hash Join degrade super-linearly ($N^{1.65}$ and $N^{1.80}$):**  
   - **Plane Sweep** narrows the search in Declination only; inside each $2r$-tall strip, the number of points grows linearly with $M$ ($M \cdot 2r / 1.15^\circ \approx 85$ strip entries at $M = 177\text{k}$), causing quadratic strip-scanning work as $N$ grows.
   - **HEALPix `nest4096`** has a **fixed** pixel resolution ($\approx 51.5''$, giving $B = 3{,}552$ buckets across Perseus). It is actually the *fastest* algorithm for small $N \le 50{,}000$, but once $N$ reaches $100\text{k} - 177\text{k}$, each fixed pixel accumulates $M / B \approx 52$ sources, degrading query cost to $\Theta(NM / B)$—slower than both Spatial Hash Grid and 3D KD-Tree while *also* losing matches across pixel edges!

---

## 4. Radius Sensitivity & The HEALPix Boundary Recall Trade-Off

Chart: [`results/radius_sensitivity.svg`](results/radius_sensitivity.svg) ($N = M = 50{,}000$)

| Radius $r$ | Spatial Hash Grid | 3D KD-Tree | Plane Sweep | HEALPix Join (`nest4096`) | HEALPix Boundary Miss Rate |
|---:|---:|---:|---:|---:|---:|
| $0.25''$ | 0.099 s | 0.290 s | 0.151 s | 0.117 s | 0.17% |
| $0.50''$ | 0.100 s | 0.263 s | 0.188 s | 0.125 s | 0.26% |
| $1.00''$ | 0.220 s | 0.294 s | 0.281 s | 0.128 s | 0.45% |
| $2.00''$ | 0.104 s | 0.299 s | 0.475 s | 0.128 s | 1.50% |
| $5.00''$ | 0.130 s | 0.389 s | 0.931 s | 0.112 s | 6.12% |
| $10.00''$ | 0.211 s | 0.390 s | 1.702 s | 0.140 s | **11.65%** |

- **Plane Sweep** slows linearly with $r$ ($0.15\text{ s} \to 1.70\text{ s}$, an $11.3\times$ slowdown) because its declination strip widens directly with $r$.
- **Spatial Hash Grid** and **3D KD-Tree** remain fast across the entire $40\times$ radius range while guaranteeing **100% exactness**.
- **HEALPix exact-key join** shows a dramatic **accuracy cliff**: as $r$ grows from $0.25''$ to $10''$ (approaching the $\sim 51.5''$ pixel width), the fraction of true matches missed across pixel boundaries climbs from **0.17% to 11.65%**. Recovering 100% recall with HEALPix requires computing the 8 spherical neighbor pixel IDs (nested bit-interleaving geometry), illustrating why naive database-key joins on precomputed spatial hashes are unsafe without neighbor probing.

---

## 5. Full-Catalog Euclid Perseus Cross-Match ($500{,}000 \times 177{,}406$, $r = 1.0''$)

Chart: [`results/perseus_astronomy.svg`](results/perseus_astronomy.svg) | Matched CSV: [`results/perseus_vis_nisp_h_matched.csv`](results/perseus_vis_nisp_h_matched.csv)

| Algorithm | Build Time | Query Time | Total Time | Distance Evals | Matches Found | Speedup vs. Brute Force |
|---|---:|---:|---:|---:|---:|---:|
| Brute Force *(extrapolated)* | — | ~6,506 s | **~1.81 hrs** | 88,703,000,000 | 197,502 | $1\times$ |
| Plane Sweep (Dec Sort + Bisect) | 0.110 s | 7.541 s | **7.651 s** | 206,166 | 197,502 | $850\times$ |
| HEALPix Hash Join (`nest4096`) | 0.019 s | 5.037 s | **5.056 s** | 26,218,587 | 196,463 *(-1,039)* | $1{,}287\times$ *(inexact)* |
| 3D KD-Tree | 0.653 s | 2.435 s | **3.088 s** | 6,466,382 | 197,502 | $2{,}107\times$ |
| **Spatial Hash Grid (3×3)** | **0.106 s** | **0.603 s** | **0.709 s** | **256,845** | **197,502** | **$9{,}177\times$** |

Using the Spatial Hash Grid, cross-matching all 500,000 VIS sources across **all three NISP bands** (`H`, `J`, `Y`) takes just **2.36 seconds total** (`0.709s` H + `0.889s` J + `0.757s` Y):
- **VIS × NISP-H:** **197,502** VIS matches (**39.50%** of VIS) linking to **158,469** unique NISP-H sources (**89.33%** of NISP-H). The 39,033 many-to-one matches reflect Euclid VIS's sharper angular resolution ($\sim 0.16''$ PSF vs. NISP's $\sim 0.3''-0.5''$), which resolves closely spaced components that blend into a single NISP detection.
- **4-Band Multi-Wavelength Detections (VIS + Y + J + H):** **166,144** sources matched across all four bands within $1.0''$.
- **Astrometric Precision:** Median VIS–NISP separation is **$0.0647''$** (95th percentile $0.8323''$).
- **Optical–NIR Color Separation ($I_E - H_E$):** Galaxies (`class_star <= 0.2`) exhibit a significantly redder median color (**$1.79$ mag**) than foreground Milky Way stars (`class_star >= 0.8`, median **$1.29$ mag**), clearly visible as two distinct loci in [`results/perseus_astronomy.svg`](results/perseus_astronomy.svg).

---

## 6. Reproducing the Results

Run the full verification, scaling benchmark, radius sweep, full-catalog cross-match, and chart generation using only standard Python 3:

```bash
python3 benchmark.py
python3 visualize.py
```
