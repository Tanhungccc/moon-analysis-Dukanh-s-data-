import hashlib
import json
import os
import warnings
import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning

OUT_DIR = r"d:\Radio Telescope\lunar_20261225\outputs\science_final"
REV1_FITS = os.path.join(OUT_DIR, "lunar_science_best_2x.fits")
REV2_FITS = os.path.join(OUT_DIR, "lunar_science_best_2x_rev2.fits")
REV1_MAN = os.path.join(OUT_DIR, "science_manifest.json")
REV2_MAN = os.path.join(OUT_DIR, "science_manifest_rev2.json")
DOC_MD = os.path.join(OUT_DIR, "PROVENANCE_AND_CAVEATS.md")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    with open(REV1_MAN, "r", encoding="utf-8") as f:
        m1 = json.load(f)

    # Read exact pixel arrays from rev1 WITHOUT modifying rev1
    with fits.open(REV1_FITS) as hdul:
        sci_data = hdul["SCI"].data.copy()
        hd_data = hdul["ERR"].data.copy()
        msk_data = hdul["MASK"].data.copy()
        h1 = hdul["SCI"].header

    # Build warning-free, strictly accurate rev2 MEF FITS (EXT1 renamed ERR -> HALFDIFF!)
    hdu0 = fits.PrimaryHDU(sci_data)
    h = hdu0.header
    cards0 = [
        ("EXTNAME", "SCI", "Linear bg-subtracted science cube"),
        ("TELESCOP", "ZWO Seestar S30 Pro", "D=30mm FL=160mm f/5.33 IRCUT"),
        ("INSTRUME", "IMX585_GRBG", "2.9um pixel 1080x1920 RAW8 crop"),
        ("OBJECT", "Moon", "95.9% waxing gibbous ~353700 km"),
        ("DATE-OBS", "2026-12-25T15:34:06.71Z", "Start of RAW-002 UTC"),
        ("PRODTYPE", "SCIENCE_P0_LINEAR", "Unsharpened linear stack"),
        ("STACKSRC", "lin_g_t25", "Global Malvar + cubic B-spline"),
        ("NFRAMES", int(h1["NFRAMES"]), "RAW-002 frames stacked"),
        ("REFFRAME", int(h1["REFFRAME"]), "global_idx ref RAW-002 #6987"),
        ("DEMOSAIC", "Malvar-He-Cutler-2004", "5x5 linear GRBG"),
        ("RESAMPLE", "Cubic-BSpline-ord3-2x", "Inverse center-matched warp"),
        ("ROTMODEL", str(h1["ROTMODEL"]), "Validated on 18 holdout frames"),
        ("ROTRMSE", float(h1["ROTRMSE"]), "Holdout rotation RMSE (deg)"),
        ("ROT_C0", float(h1["ROT_C0"]), "Linear slope coef in dq"),
        ("ROT_C1", float(h1["ROT_C1"]), "Constant offset (deg)"),
        ("PLANE1", "R", "Axis0=0: IMX585 Red (IRCUT)"),
        ("PLANE2", "G", "Axis0=1: IMX585 Green (IRCUT)"),
        ("PLANE3", "B", "Axis0=2: IMX585 Blue (IRCUT)"),
        ("CTYPE3", "RGB_BAND", "Color planes R, G, B"),
        ("BUNIT", "ADU_RAW8_BG_SUB", "Linear RAW8 ADU, no WB applied"),
        ("BG_SUB_R", float(h1["BG_SUB_R"]), "Outer-ring sky sub R (ADU)"),
        ("BG_SUB_G", float(h1["BG_SUB_G"]), "Outer-ring sky sub G (ADU)"),
        ("BG_SUB_B", float(h1["BG_SUB_B"]), "Outer-ring sky sub B (ADU)"),
        ("WB_R", float(h1["WB_R"]), "Ref WB R (NOT applied)"),
        ("WB_G", float(h1["WB_G"]), "Ref WB G (NOT applied)"),
        ("WB_B", float(h1["WB_B"]), "Ref WB B (NOT applied)"),
        ("DISP_RGX", float(h1["DISP_RGX"]), "R-G x shift removed (2x px)"),
        ("DISP_RGY", float(h1["DISP_RGY"]), "R-G y shift removed (2x px)"),
        ("DISP_BGX", float(h1["DISP_BGX"]), "B-G x shift removed (2x px)"),
        ("DISP_BGY", float(h1["DISP_BGY"]), "B-G y shift removed (2x px)"),
        ("PIXSCALE", float(h1["PIXSCALE"]), "2x plate scale (arcsec/px)"),
        ("PIXUNIT", "arcsec/px", "Unit of PIXSCALE"),
        ("WCSNOTE", "NOT_PLATE_SOLVED", "Aligned to RAW-002 #6987"),
        ("COLORCAL", "RELATIVE_ONLY", "No spectral calib, no FeO/TiO2"),
        ("HD_EXT", "HALFDIFF", "EXT1 = |early - late|/2 map"),
        ("FRC05_EL", float(h1["FRC05_EL"]), "Early-vs-late FRC=0.5 (Nyq)"),
        ("FRC14_EL", float(h1["FRC14_EL"]), "Early-vs-late FRC=0.143 (Nyq)"),
        ("RAYLEIGH", float(h1["RAYLEIGH"]), "30mm 550nm Rayleigh (arcsec)"),
        ("REV", 2, "Clean header, no truncated card"),
    ]
    for k, v, c in cards0:
        h[k] = (v, c)
    h.add_comment("Pixel arrays identical bit-for-bit to lunar_science_best_2x.fits.")
    h.add_comment("BUNIT is linear RAW8 ADU after per-Bayer bg and sky-ring removal.")
    h.add_comment("WB_R/WB_G/WB_B are optional sunlit-disk factors, NOT applied to SCI.")
    h.add_comment("EXT1=HALFDIFF is |early-late|/2 from ONE split, NOT calibrated 1-sig.")
    h.add_comment("Shared optics/ref #6987/rotation errors cancel in early-late diff.")

    # HDU 1 renamed to HALFDIFF — strictly honest label & zero truncation!
    hdu1 = fits.ImageHDU(hd_data, name="HALFDIFF")
    h1_n = hdu1.header
    h1_n["BUNIT"] = ("ADU_RAW8_BG_SUB", "Half-diff |early - late|/2")
    h1_n["STATTYPE"] = ("SINGLE_SPLIT_HALF_DIFF", "NOT calibrated 1-sigma std")
    h1_n["DF"] = (1, "One chronological split")
    h1_n["PLANE1"] = ("R", "Axis0=0: Red half-diff")
    h1_n["PLANE2"] = ("G", "Axis0=1: Green half-diff")
    h1_n["PLANE3"] = ("B", "Axis0=2: Blue half-diff")
    h1_n.add_comment("HALFDIFF = |early_half - late_half| / 2 from RAW-002 top 25%.")
    h1_n.add_comment("This is NOT a calibrated per-pixel 1-sigma uncertainty map.")
    h1_n.add_comment("For zero-mean Gaussian noise, E[|X|] ~ 0.798*sigma, not sigma.")
    h1_n.add_comment("Includes systematic differences between early and late halves.")
    h1_n.add_comment("Shared errors (optics, focus, ref #6987, bias) cancel in A - B.")

    # HDU 2: MASK
    hdu2 = fits.ImageHDU(msk_data, name="MASK")
    h2_n = hdu2.header
    h2_n["BIT1"] = ("disk_core", "Filled g>14 eroded 5px")
    h2_n["BIT2"] = ("sunlit_wb", "Used for WB_R/G/B reference")
    h2_n["BIT4"] = ("sky_ring", "r=590..660 px outside limb")

    # Enforce ZERO VerifyWarning on write and verify!
    with warnings.catch_warnings():
        warnings.simplefilter("error", VerifyWarning)
        fits.HDUList([hdu0, hdu1, hdu2]).writeto(REV2_FITS, overwrite=True)

    # Re-open, verify strict FITS compliance, and assert bit-for-bit equality with rev1!
    with warnings.catch_warnings():
        warnings.simplefilter("error", VerifyWarning)
        with fits.open(REV2_FITS) as hdul:
            hdul.verify("exception")
            assert np.array_equal(hdul["SCI"].data, sci_data), "SCI mismatch!"
            assert np.array_equal(hdul["HALFDIFF"].data, hd_data), "HALFDIFF mismatch!"
            assert np.array_equal(hdul["MASK"].data, msk_data), "MASK mismatch!"
            n_cards = {hdu.name: len(hdu.header) for hdu in hdul}

    # Build rev2 manifest JSON with full audit of rev1 truncated cards + rev2 provenance
    rev1_trunc = [
        {"hdu": "SCI", "keyword": "WB_R", "value_intact": 1.007686, "original_comment": "Optional neutral-disk WB factor for R (not applied)", "truncated_comment_in_rev1": "Optional neutral-disk WB factor for R (not appl"},
        {"hdu": "SCI", "keyword": "WB_G", "value_intact": 1.0, "original_comment": "Optional neutral-disk WB factor for G (not applied)", "truncated_comment_in_rev1": "Optional neutral-disk WB factor for G (not appl"},
        {"hdu": "SCI", "keyword": "WB_B", "value_intact": 0.946508, "original_comment": "Optional neutral-disk WB factor for B (not applied)", "truncated_comment_in_rev1": "Optional neutral-disk WB factor for B (not appl"},
        {"hdu": "ERR", "keyword": "NOTE", "value_intact": "Includes residual rotation drift + seeing + shot noise", "original_comment": "Conservative uncertainty", "truncated_comment_in_rev1": "Conservativ"},
    ]

    # Measure HALFDIFF descriptive stats cleanly
    core = (msk_data & 1) > 0
    sun = (msk_data & 2) > 0
    sky = (msk_data & 4) > 0
    g_s, g_e = sci_data[1], hd_data[1]
    ys, xs = np.where(g_s > 20.0)
    cy, cx = float(ys.mean()), float(xs.mean())
    yy, xx = np.ogrid[:1408, :1408]
    rr = np.hypot(yy - cy, xx - cx)
    quad_stats = {}
    for qn, mq in [
        ("NW", core & (yy < cy) & (xx < cx)),
        ("NE", core & (yy < cy) & (xx >= cx)),
        ("SW", core & (yy >= cy) & (xx < cx)),
        ("SE", core & (yy >= cy) & (xx >= cx)),
    ]:
        quad_stats[qn] = {
            "med_adu": round(float(np.median(g_e[mq])), 4),
            "med_frac_pct": round(float(100.0 * np.median(g_e[mq] / np.maximum(g_s[mq], 1.0))), 3),
        }

    m2 = dict(m1)
    m2["revision"] = 2
    m2["supersedes_metadata_of"] = os.path.basename(REV1_FITS)
    m2["final_product_rev2"] = REV2_FITS
    m2["pixel_data_identical_to_rev1"] = True
    m2["astropy_verify_warnings_rev2"] = 0
    m2["ext1_renamed"] = "ERR -> HALFDIFF (|early_half - late_half| / 2; NOT calibrated 1-sigma)"
    m2["rev1_truncated_cards_audit"] = rev1_trunc
    m2["halfdiff_measured_facts"] = {
        "definition": "|early_half - late_half| / 2 from one chronological split of RAW-002 top 25%",
        "rgb_core_medians_adu": {
            "R": round(float(np.median(hd_data[0][core])), 4),
            "G": round(float(np.median(hd_data[1][core])), 4),
            "B": round(float(np.median(hd_data[2][core])), 4),
        },
        "g_sunlit_median_frac_pct": round(float(100.0 * np.median(g_e[sun] / np.maximum(g_s[sun], 1.0))), 3),
        "g_pearson_r_with_sci_on_core": round(float(np.corrcoef(g_s[core], g_e[core])[0, 1]), 4),
        "g_sky_ring_med_adu": round(float(np.median(g_e[sky])), 4),
        "quadrants_g": quad_stats,
        "outer_radial_note": "Outside disk, median HALFDIFF_G decreases from 0.269 ADU (r=545..560) to minimum 0.052 ADU (r=640..655), then rises to 0.302 ADU (r=680..695) near the crop edge.",
        "unverified_hypotheses_for_structure": [
            "Broad ~1.4% fractional difference stronger in B > G > R (1.27 > 1.00 > 0.89 ADU): consistent with slow transparency/haze/extinction or gain/exposure drift, NOT independently confirmed without a photometric standard.",
            "Concentric outer minimum/rise near r>=660 px: possibly scattered-light drift and/or rotated frame border coverage differences near crop edges (unverified).",
            "Thin limb crescent and terminator rim traces: consistent with residual Alt-Az rotation drift (~0.03 deg RMSE, ~0.08 deg max) and/or slow lunar libration over the 10-min span (not separated from each other).",
        ],
        "not_captured_by_halfdiff": [
            "Shared optics, focus, aberrations, and diffraction limits.",
            "Shared reference frame (RAW-002 #6987) and shared rotation-model bias.",
            "Shared demosaic/resampling bias (Malvar-He-Cutler + cubic B-spline).",
            "Shared calibration residuals (per-Bayer pedestal, outer sky ring subtraction, uncalibrated spectral response).",
            "Single split has only 1 degree of freedom per pixel; for Gaussian noise E[|X|] ~= 0.798 * sigma, not calibrated sigma.",
        ],
    }
    m2["header_card_counts_rev2"] = n_cards
    m2["checksums_sha256_rev2"] = {
        "rev1_fits_untouched": sha256_file(REV1_FITS),
        "rev2_fits": sha256_file(REV2_FITS),
        "rev1_manifest_untouched": sha256_file(REV1_MAN),
        "frames_used_csv": sha256_file(os.path.join(OUT_DIR, "frames_used_raw002.csv")),
    }
    with open(REV2_MAN, "w", encoding="utf-8") as f:
        json.dump(m2, f, indent=2)

    # Write concise human-readable provenance & caveats file
    md = f"""# Lunar Science Package — Provenance & Caveats (rev2)

- **Primary science FITS (recommended, warning-free):** `lunar_science_best_2x_rev2.fits`
  - SHA-256: `{m2['checksums_sha256_rev2']['rev2_fits']}`
  - Bit-for-bit identical pixel arrays (`SCI`, `HALFDIFF`, `MASK`) to `lunar_science_best_2x.fits` (kept untouched).
  - `astropy.io.fits.verify('exception')` and `VerifyWarning`-as-error: **0 warnings, 0 truncated cards**.
- **Previous file (untouched):** `lunar_science_best_2x.fits` (`{m2['checksums_sha256_rev2']['rev1_fits_untouched']}`)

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
  - Core median `HALFDIFF`: `R = {m2['halfdiff_measured_facts']['rgb_core_medians_adu']['R']} ADU`, `G = {m2['halfdiff_measured_facts']['rgb_core_medians_adu']['G']} ADU`, `B = {m2['halfdiff_measured_facts']['rgb_core_medians_adu']['B']} ADU`.
  - Sunlit median fractional difference (`G`): **`{m2['halfdiff_measured_facts']['g_sunlit_median_frac_pct']}%`** (`Pearson r(SCI_G, HALFDIFF_G) = {m2['halfdiff_measured_facts']['g_pearson_r_with_sci_on_core']}` on disk core).
  - Uniform fractional level across all 4 quadrants: NW `{quad_stats['NW']['med_frac_pct']}%`, NE `{quad_stats['NE']['med_frac_pct']}%`, SW `{quad_stats['SW']['med_frac_pct']}%`, SE `{quad_stats['SE']['med_frac_pct']}%`.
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
"""
    with open(DOC_MD, "w", encoding="utf-8") as f:
        f.write(md)

    print("SUCCESS rev2 written & verified with 0 VerifyWarnings!")
    print("  REV2_FITS:", REV2_FITS, "SHA256:", m2["checksums_sha256_rev2"]["rev2_fits"][:16] + "...")
    print("  Card counts:", n_cards)


if __name__ == "__main__":
    main()
