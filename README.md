# Lunar Imaging & Scientific Analysis Pipeline (2026-12-25)

High-precision lucky-imaging stacking, empirical Alt-Az field de-rotation, **True Bayer Drizzle 2×**, multi-point local alignment (`MAP 7×7`), Richardson-Lucy deconvolution, **AstroSurface-style 5-layer *à trous* wavelet sharpening**, and quantitative ablation on **ZWO Seestar S30 Pro** RAW8 lunar video data (Dukanh's dataset).

> **Raw data:** The two uncompressed OpenDML RAW8 AVI files (`18.44 GB`, `8,889` frames) and original zip archives are stored on Google Drive and intentionally excluded from this repository. Compact per-frame telemetry (`data/`), all reproducible Rust/Python/CuPy code, diagnostic figures, JSON reports, and linear 32-bit float FITS masters are included here.

---

## Key Results Preview

![V2 Hybrid RL + Wavelet Moon](outputs/v2/05_v2_hybrid_rl_wavelet_2x.png)

| V2 Mineral Moon (Flattened Illumination, Zero Halo) | V1 Benchmark vs Seestar Onboard Stack |
| :---: | :---: |
| ![V2 Mineral Moon](outputs/v2/06_v2_mineral_hybrid_2x.png) | ![V1 Benchmark](outputs/comparison_benchmark.png) |

---

## 1. Dataset & Observing Conditions

- **Instrument:** ZWO Seestar S30 Pro (`30 mm` aperture, `160 mm` focal length, `f/5.33` APO quadruplet, `IRCUT` filter)
- **Sensor:** Sony IMX585 (`2.9 µm` pixels, `1080×1920` portrait crop, `RAW8` Bayer `GRBG`, `EQMODE = 0` Alt-Az)
- **Plate scale & diffraction limit:** `3.74″/px` (native `1×`), `1.87″/px` (Bayer Drizzle `2×`); Rayleigh limit at `550 nm` = **`4.61″`** (~`7.9 km` on the Moon)
- **Site & epoch:** `10.8817°N, 106.8110°E` (HCMC, Vietnam), `2026-12-25 15:31:44 – 15:45:52 UTC` (`22:31 – 22:46 UTC+7`)
- **Lunar ephemeris (`astropy`):** Waxing gibbous **95.9%** illuminated, distance **`353,700 km`** (near perigee), angular diameter **`2026″` (`542 px`)**, altitude **`44.8° → 47.9°`**
- **Raw video inventory (stored on Drive):**
  - `2026-12-25-223143-Lunar-RAW-001.avi` — `3.41 GB`, `1,644` frames, `13.00 fps`, `126 s`, `33.5°C`
  - `2026-12-25-223406-Lunar-RAW-002.avi` — `15.03 GB`, `7,245` frames, `12.07 fps`, `600 s`, `37.4°C`
  - Reference baseline inside archive: `Video_Stacked_Lunar_20261225-224820.fit` (`16-bit RGB`, `SHARPEN='10,1,1,1,1,1,'`) + 4 × `Capture_Raw_Lunar_*.fit` (`STACKCNT=13`)

---

## 2. Critical Technical Findings (Data-Driven)

1. **OpenCV fails on Seestar OpenDML RAW8 AVIs (`pal8` error):** Solved with a zero-dependency multi-threaded **Rust** OpenDML super-index (`indx` → `ix00`) binary reader (`lunar_core`), scanning all `8,889` frames (`18.44 GB`) and writing even-aligned `704×704` RAW8 ROIs in **`11.99 s`** (`1.54 GB/s`).
2. **Hidden `+5.0 ADU` Blue-channel pedestal in RAW8:** Per-channel sky medians across `8,786` valid frames are `G1 = 3.0478`, `G2 = 3.0495`, `R = 3.4561`, **`B = 8.0007` ADU** (matching the `2056 - 771 = 1285 ≈ 5 × 257` offset in Seestar's 16-bit FITS). Subtracted per Bayer sub-lattice to avoid false blue tint and corrupt color ratios.
3. **Verified Bayer order & orientation:** **`GRBG`**, no vertical flip (`r = 0.9973` vs Seestar FITS), confirmed physically by lunar mineralogy (*Mare Tranquillitatis* blue, *Mare Serenitatis* warm amber, highlands neutral ivory).
4. **Alt-Az field rotation (`EQMODE = 0`):** Parallactic angle rotates **`1.31°`** within `RAW-002` (`1.61°` combined), which smears the lunar limb by **`6.15 – 7.57 px`** without de-rotation.
   - Pure ephemeris de-rotation (`+Δq`) raises mean correlation peak from `0.2961` (no derot) to `0.4906` (`+65.7%`).
   - **V2 empirical calibration** across 31 sharp frames (30/31 inliers): **`θ(t) = 1.16639 · Δq(t) − 0.01745°`**, cutting rotation **RMSE 3.07×** (`0.0973° → 0.0317°`, max `0.1989° → 0.0667°`, limb smear **`0.460 → 0.150 px`** at `1×`).
5. **RAW-001 transient & transparency QC:** `RAW-001` had a `Δcy ≈ +250 px` jump near the end and `62` auto-exposure spike frames (`t = 101–105 s`, `disk_mean_g` jumped `77 → 161 ADU`). A thin-haze dip at `t ≈ 510–540 s` was also automatically rejected.
6. **Hardware:** AMD Ryzen 9 8940HX (`16C/32T`), `15.3 GB` RAM (streaming architecture avoids loading `18.44 GB` into memory), NVIDIA GeForce RTX 5060 Laptop GPU (`8.52 GB` VRAM, CuPy `14.2.0`).

---

## 3. Quantitative Ablation & Sharpening Results

### 3.1 Stacking & Alignment Ablation (Sunlit-Limb PSF FWHM across 18 rays)

| Configuration | Frames | Scale | De-rotation | Median FWHM (IQR) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Seestar_Video_Stacked_1x.fit` | — | `1×` | Onboard | **11.54″** (`8.53″–12.40″`) | Seestar baseline (`SHARPEN=10`) |
| `baseline_single_best_1x` | 1 | `1×` | — | **8.63″** (`7.94″–8.98″`) | Sharpest single frame (`RAW-002 #5343`) |
| `all_top20_derot_1x` | 1,625 | `1×` | V1 | **8.29″** (`7.94″–8.98″`) | Undersampled `1×` stack |
| `raw002_top15_noderot_2x` | 1,038 | `2×` | **Off** | **7.42″** (`6.91″–8.29″`) | Visible Alt-Az smear |
| `raw002_top50_derot_2x` | 3,460 | `2×` | V1 | **7.25″** (`6.65″–7.86″`) | Diluted by poorer seeing frames |
| `raw002_top15_derot_2x` | 1,038 | `2×` | V1 | **6.91″** (`6.30″–7.51″`) | `−0.51″` sharper than no-derot |
| `all_top20_derot_2x` | 1,625 | `2×` | V1 | **6.91″** (`6.30″–7.25″`) | Clean `RAW-001 + RAW-002` merge |
| `raw002_top15_map_2x` | 1,038 | `2×` | V1 + `MAP 7×7` | **6.56″** (`6.21″–6.91″`) | V1 sharpest (`−24%` vs single, `−43%` vs Seestar) |
| **`all_top20_map_v2_2x`** | **1,625** | **`2×`** | **V2 + `MAP 7×7`** | **6.56″** (`6.30″–7.16″`) | **V2 best: +56% frames at same 6.56″ limit** |

*(V2 median FFT alignment correlation peak across 8,129 frames improved from `0.5546` → **`0.5629`**.)*

### 3.2 Sharpening Comparison (V2 `all_top20_map_v2_2x`)

| Method | Sky Noise `σ` (ADU) | Highlight Ratio (`max / p99.5`) | Summary |
| :--- | :---: | :---: | :--- |
| `linear_v2` | `0.1397` | `1.436` | Unsharpened linear science master |
| `rl_16` (Pure RL, `σ=0.82 px`) | `0.2307` | `1.322` | Sharp, `+65%` sky noise |
| `wavelet_balanced` (5-layer B3-spline) | **`0.1401`** | `1.517` | Soft noise gating keeps sky noise flat (`+0.3%`) |
| `wavelet_crisp` (5-layer B3-spline) | **`0.1403`** | `1.559` | High micro-contrast, clean sky |
| **`hybrid_rl_wavelet`** (RL 8 it + Wavelets) | **`0.1861`** | **`1.426`** | **Best overall: −19% noise vs RL16, zero highlight halo** |

| V2 Rotation Calibration | V2 Sharpening Comparison |
| :---: | :---: |
| ![V2 Rotation Fit](outputs/v2/rotation_calibration_v2.png) | ![V2 Sharpening](outputs/v2/comparison_v2_sharpening.png) |

| Relative B/R Ratio Map (`p05=0.965`, `p95=1.039`) | Split-Half FRC Resolution Curves |
| :---: | :---: |
| ![B/R Map](outputs/mineral_br_ratio_map.png) | ![FRC Curves](outputs/frc_resolution_ablation.png) |

---

## 4. Scientific Limitations (Honest Scope)

- **Qualitative Mineral Moon only:** Because the S30 Pro uses an **`IRCUT`** visible RGB filter (no `750 nm` / `950 nm` bands), classical Lucey et al. (2000) equations **cannot** be applied to infer quantitative `FeO` / `TiO2` weight percentages or `OMAT`.
- **Optical & seeing floor:** At `D = 30 mm`, Rayleigh resolution is `4.61″` (~`7.9 km`); `6.56″` reflects seeing + optics convolution. Features smaller than ~`8–11 km` are unresolved.
- **No dark/flat frames:** Mitigated by per-channel sky pedestal subtraction and MAD sigma-clipping during Bayer Drizzle.
- **Seeing `r₀` caveat:** Opposite-limb differential motion near the soft gibbous terminator (axis `90°`) overestimates `r₀`-derived seeing; only sunlit axis `0°` (`r₀ ≈ 1.5 cm`, FWHM `~7.5″`) is informative as a rough order-of-magnitude reference.
- **Impact flash scan:** No outer-sky transient/cosmic/impact-flash candidates were detected; at `95.9%` illumination the night side is only `4.1%` (unsuitable for systematic impact flash hunting).

---

## 5. Repository Structure

```text
lunar_core/                 Zero-dependency Rust OpenDML AVI scanner & SER v3 exporter
  Cargo.toml / Cargo.lock
  src/main.rs
analyze_metrics.py          Ephemeris, quality ranking, limb seeing proxy, diagnostics
stack_gpu.py                CuPy GPU derotation, FFT alignment, Bayer Drizzle 2x, MAP 7x7, FRC
postprocess_science.py      Limb PSF FWHM, RL deconvolution, Mineral Moon, B/R map, V1 plots
v2_derot_and_wavelet.py     Empirical rotation fit (V2), AstroSurface-style à trous wavelets
data/                       Compact per-frame CSV/JSON/NPZ telemetry (no raw video)
outputs/                    V1 benchmark, linear FITS master, Mineral Moon, FRC, diagnostics
outputs/v2/                 V2 calibrated linear FITS, RL/Wavelet/Hybrid PNGs, V2 report
```

---

## 6. Reproducing from Raw Data

1. Download the raw `.avi` files and zip archives from Drive locally.
2. Build and run the Rust scanner (`~12 s` on NVMe, outputs `rois_raw8.bin` & `frame_metrics.csv`):
   ```bash
   cargo build --release --manifest-path lunar_core/Cargo.toml
   ./target/release/lunar_core scan <RAW-001.avi> <RAW-002.avi> D:/tmp/lunar_stack_20261225/analysis 12
   ```
3. Run the analysis, V1 GPU ablation, post-processing, and V2 calibration/wavelets:
   ```bash
   python analyze_metrics.py
   python stack_gpu.py
   python postprocess_science.py
   python v2_derot_and_wavelet.py
   ```
4. Export a V2-calibrated, de-rotated `2,500`-frame `.ser` file for AutoStakkert! 4 / AstroSurface / Siril (`~30 s`):
   ```bash
   ./target/release/lunar_core export-ser D:/tmp/lunar_stack_20261225/analysis/rois_raw8.bin D:/tmp/lunar_stack_20261225/analysis/alignment_manifest_v2_top2500.csv lunar_raw002_top2500_derot_rgb8.ser
   ```

*(Note: paths at the top of the Python scripts point to `D:\tmp\lunar_stack_20261225` and `d:\Radio Telescope\lunar_20261225\outputs`; adjust those constants if running on another machine.)*
