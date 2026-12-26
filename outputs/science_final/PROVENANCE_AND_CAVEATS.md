# Lunar Science Package — Provenance & Caveats (rev2)

- **Primary science FITS (recommended, warning-free):** `lunar_science_best_2x_rev2.fits`
  - SHA-256: `210b47c432e52a3eb82b2ecb1fdd32087eb0b231f0993ab7d0a1f9b3c366cc1f`
  - Bit-for-bit identical pixel arrays (`SCI`, `HALFDIFF`, `MASK`) to `lunar_science_best_2x.fits` (kept untouched).
  - `astropy.io.fits.verify('exception')` and `VerifyWarning`-as-error: **0 warnings, 0 truncated cards**.
- **Previous file (untouched):** `lunar_science_best_2x.fits` (`8fe3fe0bc685840ea8d64bb73e545f1d62c73461871f13fee7f1b235724202ae`)

## Audit of `VerifyWarning` in rev1 (`lunar_science_best_2x.fits`)
Four comment strings exceeded FITS 80-column limit and were truncated (all keyword **values** and provenance remained intact):
1. `SCI.WB_R` (`1.007686`): comment truncated at `... (not appl`
2. `SCI.WB_G` (`1.0`): comment truncated at `... (not appl`
3. `SCI.WB_B` (`0.946508`): comment truncated at `... (not appl`
4. `ERR.NOTE` (`'Includes residual rotation drift + seeing + shot noise'`): comment truncated at `Conservativ`

All four cards are cleanly shortened in `rev2`, with full notes moved to standard `COMMENT` cards.

## Extension 1 renamed: `ERR` → `HALFDIFF`
- `HALFDIFF = |early_half - late_half| / 2` from **one** chronological split-sample of `RAW-002` top 25% (`N = 1,729` frames).
- It is **not** a calibrated per-pixel `1σ` standard deviation map:
  - Single split has only 1 degree of freedom per pixel (for pure zero-mean Gaussian noise, `E[|X|] ≈ 0.798 σ`).
  - Contains real systematic differences between the early and late halves (not purely random noise).
  - Shared errors **cancel out** in `early - late` and are **not** captured: telescope optics/focus/aberration, reference frame `RAW-002 #6987`, common rotation-model bias, Malvar/cubic B-spline bias, and pedestal/dispersion calibration residuals.
  - The two halves come from the same 10-minute video and are **not** independent astronomical observations.

## Measured `HALFDIFF` facts vs unverified hypotheses
- **Measured facts:**
  - Core median `HALFDIFF`: `R = 0.8858 ADU`, `G = 1.0025 ADU`, `B = 1.2695 ADU`.
  - Sunlit median fractional difference (`G`): **`1.409%`** (`Pearson r(SCI_G, HALFDIFF_G) = 0.5662` on disk core).
  - Uniform fractional level across all 4 quadrants: NW `1.378%`, NE `1.543%`, SW `1.235%`, SE `1.408%`.
  - Outside the disk, radial median `HALFDIFF_G` drops from `0.269 ADU` (`r = 545..560 px`) to `0.052 ADU` (`r = 640..655 px`), then rises again to `0.302 ADU` (`r = 680..695 px`) near the crop edge.
- **Unverified hypotheses (require independent data to confirm):**
  - Wavelength-ordered `B > G > R` `~1.4%` multiplicative difference may come from slow transparency/haze/extinction drift or gain/exposure variation (no photometric standard star available).
  - Outer radial rise at `r >= 660 px` may involve rotated-frame edge coverage or scattered-light drift.
  - Thin limb crescent and terminator rim differences may combine residual Alt-Az rotation drift (`~0.03°` RMSE, `~0.08°` max) and slight lunar libration across the 10-minute span.

## Units, calibration & limits
- `SCI` planes: axis 0 `[0, 1, 2]` = `R, G, B` (`IRCUT` broad visible bands); `BUNIT = ADU_RAW8_BG_SUB` (linear, no WB applied).
- `WB_R/WB_G/WB_B` are recorded for optional neutral-disk white balance only.
- `COLORCAL = RELATIVE_ONLY`: `B/R` and Mineral Moon images show relative visible-band contrast only, **not** quantitative `%FeO/%TiO2`.
- `WCSNOTE = NOT_PLATE_SOLVED`: oriented to reference frame `RAW-002 #6987`; `PIXSCALE = 1.86928 arcsec/px`.
- Diffraction limits (`30 mm`): Rayleigh `4.61″` (`550 nm`), Dawes `3.87″`, incoherent OTF cutoff `3.78″/cyc` (`550 nm`).
