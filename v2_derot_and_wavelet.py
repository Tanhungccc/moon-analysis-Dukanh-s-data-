import json
import os
import time
import numpy as np
import cupy as cp
from cupyx.scipy import ndimage as cp_ndi
from astropy.io import fits
from scipy.ndimage import convolve, binary_fill_holes, binary_erosion, gaussian_filter
from skimage.restoration import richardson_lucy
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import shared helpers from our repo scripts
import sys
sys.path.insert(0, r"d:\Radio Telescope\lunar_20261225")
from stack_gpu import (
    load_table, green_half_gpu, make_highpass_window, phase_corr_shift,
    drizzle_bayer_gpu, map_stack_gpu, ROI_SIZE, HALF,
)
from postprocess_science import (
    measure_limb_psf_fwhm, white_balance_highlands, lommel_seeliger_approx,
    make_mineral_moon, save_rgb_png, make_gaussian_psf, run_rl_deconv,
    PLATE_1X,
)

WORK = r"D:\tmp\lunar_stack_20261225"
ROI_BIN = os.path.join(WORK, "analysis", "rois_raw8.bin")
TABLE_CSV = os.path.join(WORK, "analysis", "frame_table.csv")
ALIGN_NPZ = os.path.join(WORK, "analysis", "alignment_results.npz")
OUT_DIR = r"d:\Radio Telescope\lunar_20261225\outputs"
V2_DIR = os.path.join(OUT_DIR, "v2")
os.makedirs(V2_DIR, exist_ok=True)


def fit_empirical_rotation(mm, tbl, ref_idx, win, bp):
    # Measure exact rotation angle of ~32 sharp frames spread across BOTH RAW-001 and RAW-002
    # relative to ref_idx with 0.01 deg parabolic precision!
    valid = np.where((tbl["good_trans"] > 0.5) & (tbl["q_score"] > 0.45))[0]
    # Ensure good coverage across time (divide timeline into 32 bins, pick sharpest in each bin)
    t = tbl["t_rel_s"]
    edges = np.linspace(t[valid].min(), t[valid].max(), 33)
    picks = []
    for i in range(32):
        m = valid[(t[valid] >= edges[i]) & (t[valid] < edges[i + 1])]
        if len(m) > 0:
            picks.append(int(m[np.argmax(tbl["q_score"][m])]))
    picks = sorted(set(picks))

    q_ref = float(tbl["q_deg"][ref_idx])
    t_ref = float(tbl["t_rel_s"][ref_idx])
    ref_g = green_half_gpu(mm[ref_idx], float(tbl["bg_g1"][ref_idx]), float(tbl["bg_g2"][ref_idx]))
    ref_fft_conj = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win) * bp)

    rows = []
    for gi in picks:
        dq = float(tbl["q_deg"][gi] - q_ref)
        dt = float(tbl["t_rel_s"][gi] - t_ref)
        g = green_half_gpu(mm[gi], float(tbl["bg_g1"][gi]), float(tbl["bg_g2"][gi]))
        # Coarse scan around dq ± 0.6 deg (step 0.05 deg)
        angs = np.linspace(dq - 0.60, dq + 0.60, 25)
        pks = []
        for a in angs:
            gr = cp_ndi.rotate(g, float(a), reshape=False, order=1, mode="constant", cval=0.0)
            _, _, pk = phase_corr_shift(ref_fft_conj, gr, win, bp)
            pks.append(pk)
        pks = np.array(pks)
        bi = int(np.argmax(pks))
        best_a = float(angs[bi])
        best_pk = float(pks[bi])
        # Parabolic sub-step refinement
        if 0 < bi < len(angs) - 1:
            p0, p1, p2 = pks[bi - 1], pks[bi], pks[bi + 1]
            den = p0 - 2.0 * p1 + p2
            if abs(den) > 1e-8:
                best_a += float(np.clip(0.5 * (p0 - p2) / den, -0.5, 0.5)) * (angs[1] - angs[0])
        # Fine scan around best_a ± 0.08 deg (step 0.02 deg) using cubic spline rotation for maximum precision!
        angs2 = np.linspace(best_a - 0.08, best_a + 0.08, 9)
        pks2 = []
        for a in angs2:
            gr = cp_ndi.rotate(g, float(a), reshape=False, order=3, mode="constant", cval=0.0)
            _, _, pk = phase_corr_shift(ref_fft_conj, gr, win, bp)
            pks2.append(pk)
        pks2 = np.array(pks2)
        bi2 = int(np.argmax(pks2))
        fine_a = float(angs2[bi2])
        if 0 < bi2 < len(angs2) - 1:
            p0, p1, p2 = pks2[bi2 - 1], pks2[bi2], pks2[bi2 + 1]
            den = p0 - 2.0 * p1 + p2
            if abs(den) > 1e-8:
                fine_a += float(np.clip(0.5 * (p0 - p2) / den, -0.5, 0.5)) * (angs2[1] - angs2[0])
        rows.append({
            "gi": gi,
            "vid": int(tbl["video_id"][gi]),
            "t_rel_s": float(tbl["t_rel_s"][gi]),
            "dt_s": dt,
            "dq_deg": dq,
            "theta_emp_deg": fine_a,
            "resid_deg": fine_a - dq,
            "peak": float(pks2[bi2]),
        })

    # Keep only strong correlation matches (peak > 0.35)
    good = [r for r in rows if r["peak"] > 0.35]
    dq_arr = np.array([r["dq_deg"] for r in good])
    dt_arr = np.array([r["dt_deg"] if "dt_deg" in r else r["dt_s"] for r in good])
    th_arr = np.array([r["theta_emp_deg"] for r in good])
    res_raw = th_arr - dq_arr

    # Fit linear model: theta_emp = a * dq + b (with robust 2-sigma iteratively reweighted refit)
    coef = np.polyfit(dq_arr, th_arr, 1)
    fit1 = np.polyval(coef, dq_arr)
    mad1 = 1.4826 * np.median(np.abs(th_arr - fit1))
    inlier = np.abs(th_arr - fit1) <= max(2.5 * mad1, 0.04)
    coef = np.polyfit(dq_arr[inlier], th_arr[inlier], 1)
    fit_in = np.polyval(coef, dq_arr[inlier])
    rmse_raw = float(np.sqrt(np.mean(res_raw[inlier] ** 2)))
    rmse_fit = float(np.sqrt(np.mean((th_arr[inlier] - fit_in) ** 2)))
    max_raw = float(np.max(np.abs(res_raw[inlier])))
    max_fit = float(np.max(np.abs(th_arr[inlier] - fit_in)))

    # Also test linear-in-time drift model theta_emp = dq + c1 * dt + c0
    dcoef_t = np.polyfit(dt_arr[inlier], res_raw[inlier], 1)
    rmse_time = float(np.sqrt(np.mean((res_raw[inlier] - np.polyval(dcoef_t, dt_arr[inlier])) ** 2)))

    # Plot rotation calibration curve!
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]}, facecolor="#FFFFFF")
    t_all = np.array([r["t_rel_s"] for r in good])
    v1 = np.array([r["vid"] == 1 for r in good])
    v2 = ~v1
    ax1.plot(t_all[v1], th_arr[v1], "o", color="#1f77b4", ms=6, label="Empirical RAW-001")
    ax1.plot(t_all[v2], th_arr[v2], "o", color="#d95f02", ms=5.5, label="Empirical RAW-002")
    order = np.argsort(t_all)
    ax1.plot(t_all[order], dq_arr[order], "--", color="#666", lw=1.2, label="Pure ephemeris Δq(t)")
    ax1.plot(t_all[order], np.polyval(coef, dq_arr[order]), "-", color="#111", lw=1.3, label=f"Calibrated fit: {coef[0]:.4f}·Δq {coef[1]:+.4f}°")
    ax1.set_ylabel("Rotation angle vs ref (deg)")
    ax1.set_title(f"Empirical Alt-Az Rotation Calibration (inliers={inlier.sum()}/{len(good)}, ref=RAW-002 #{int(tbl['frame_idx'][ref_idx])})")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.grid(alpha=0.25, lw=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.axhline(0, color="#666", ls="--", lw=1.0)
    ax2.plot(t_all[inlier], res_raw[inlier], "o", color="#d62728", ms=5, alpha=0.85, label=f"Before fit (RMSE={rmse_raw:.4f}°, max={max_raw:.4f}°)")
    ax2.plot(t_all[inlier], th_arr[inlier] - fit_in, "s", color="#2ca02c", ms=4.5, alpha=0.9, label=f"After fit (RMSE={rmse_fit:.4f}°, max={max_fit:.4f}°)")
    ax2.set_ylabel("Residual θ − model (deg)")
    ax2.set_xlabel("Time since 2026-12-25T15:31:44.27Z (s)")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax2.grid(alpha=0.25, lw=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(V2_DIR, "rotation_calibration_v2.png"), dpi=160)
    plt.close(fig)

    info = {
        "n_measured": len(rows),
        "n_good_corr": len(good),
        "n_inliers": int(inlier.sum()),
        "fit_slope_a": round(float(coef[0]), 6),
        "fit_intercept_b_deg": round(float(coef[1]), 6),
        "drift_rate_deg_per_min": round(float(dcoef_t[0] * 60.0), 6),
        "rmse_before_deg": round(rmse_raw, 5),
        "rmse_after_deg": round(rmse_fit, 5),
        "rmse_time_model_deg": round(rmse_time, 5),
        "max_abs_before_deg": round(max_raw, 5),
        "max_abs_after_deg": round(max_fit, 5),
        "limb_smear_before_px_1x": round(float(271.0 * np.radians(rmse_raw)), 3),
        "limb_smear_after_px_1x": round(float(271.0 * np.radians(rmse_fit)), 3),
        "samples": rows,
    }
    print(f"[DEROT-V2] theta = {coef[0]:.5f} * dq {coef[1]:+.5f} deg | RMSE: {rmse_raw:.4f}° -> {rmse_fit:.4f}° (max {max_raw:.4f}° -> {max_fit:.4f}°)")
    print(f"           extra drift rate: {dcoef_t[0]*60.0:+.5f} deg/min | limb RMSE: {info['limb_smear_before_px_1x']:.3f} -> {info['limb_smear_after_px_1x']:.3f} px (1x)")
    return float(coef[0]), float(coef[1]), info


def b3_spline_kernel_1d(dilation):
    # Classical B3-spline [1, 4, 6, 4, 1] / 16 dilated by 2^k (Starck & Murtagh / AstroSurface à trous)
    step = 1 << dilation
    k = np.zeros(4 * step + 1, dtype=np.float32)
    k[0] = 1.0 / 16.0
    k[step] = 4.0 / 16.0
    k[2 * step] = 6.0 / 16.0
    k[3 * step] = 4.0 / 16.0
    k[4 * step] = 1.0 / 16.0
    return k


def atrous_decompose(img, n_layers=5):
    # Separable 2D à trous wavelet decomposition (exact lossless reconstruction: sum(layers) + residual == img)
    c = img.astype(np.float32).copy()
    layers = []
    for k in range(n_layers):
        k1 = b3_spline_kernel_1d(k)
        s = convolve(c, k1[None, :], mode="nearest")
        s = convolve(s, k1[:, None], mode="nearest")
        layers.append(c - s)
        c = s
    return layers, c


def astrosurface_wavelet_sharpen(rgb_wb, gains, noise_thresh_sigmas, hl_protect=True):
    # Operate strictly on luminance Y so chromatic noise is NOT amplified (just like AstroSurface / RegiStax L-mode!)
    r, g, b = rgb_wb[0], rgb_wb[1], rgb_wb[2]
    y = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    vmax = max(float(np.percentile(y[y > 4.0], 99.9)), 1.0)
    yn = y / vmax
    # Measure sky noise background mask (far from Moon)
    sky_mask = y < 2.0
    layers, resid = atrous_decompose(yn, n_layers=len(noise_thresh_sigmas))

    y_out = resid.copy()
    for w_layer, gain, n_sig in zip(layers, gains, noise_thresh_sigmas):
        # Estimate layer noise sigma from sky margin via MAD
        if sky_mask.sum() > 1000:
            sig = 1.4826 * float(np.median(np.abs(w_layer[sky_mask])))
        else:
            sig = float(np.std(w_layer)) * 0.1
        thr = max(n_sig * sig, 0.0)
        # Soft noise gating (shrink tiny noise fluctuations smoothly, keep crisp crater walls!)
        mag = np.abs(w_layer)
        # Smooth soft-gate factor in [0, 1]
        gate = np.where(mag > thr, (mag - thr) / np.maximum(mag, 1e-8), 0.0) if thr > 0 else np.ones_like(mag)
        if hl_protect:
            # Gentle damping near saturated/sunlit highlights (>0.85) to prevent bright limb ringing halo
            damp = np.clip(1.0 - 0.45 * np.clip((yn - 0.80) / 0.25, 0.0, 1.0), 0.45, 1.0)
        else:
            damp = 1.0
        w_scaled = w_layer + (gain - 1.0) * w_layer * gate * damp
        y_out += w_scaled

    y_sharp = np.clip(y_out * vmax, 0.0, None)
    # Reapply luminance ratio back onto RGB channels (preserves exact color balance!)
    ratio = y_sharp / np.maximum(y, 1e-4)
    ratio = np.where(y > 0.5, np.clip(ratio, 0.0, 3.0), 1.0)
    out = np.zeros_like(rgb_wb)
    out[0] = np.clip(r * ratio, 0.0, None)
    out[1] = np.clip(g * ratio, 0.0, None)
    out[2] = np.clip(b * ratio, 0.0, None)
    return out


def to_disp(arr, vmax_pct=99.88, gamma=1.12):
    im = np.transpose(arr, (1, 2, 0)).astype(np.float32)
    p = im[:, :, 1][im[:, :, 1] > 1.0]
    vm = float(np.percentile(p, vmax_pct)) if len(p) > 100 else 1.0
    return np.clip(im / vm, 0.0, 1.0) ** (1.0 / gamma)


def main():
    t0 = time.time()
    tbl = load_table(TABLE_CSV)
    al = np.load(ALIGN_NPZ)
    ref_idx = int(al["ref_idx"])
    n_tot = len(tbl["global_idx"])
    mm = np.memmap(ROI_BIN, dtype=np.uint8, mode="r", shape=(n_tot, ROI_SIZE, ROI_SIZE))

    # 1. Empirical rotation residual calibration!
    win, bp = make_highpass_window(HALF)
    slope_a, intercept_b, rot_cal_info = fit_empirical_rotation(mm, tbl, ref_idx, win, bp)

    # 2. Re-align ALL good frames using calibrated empirical rotation model!
    q_ref = float(tbl["q_deg"][ref_idx])
    ref_g = green_half_gpu(mm[ref_idx], float(tbl["bg_g1"][ref_idx]), float(tbl["bg_g2"][ref_idx]))
    ref_fft_conj = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win) * bp)

    good_idx = np.where(tbl["good_trans"] > 0.5)[0]
    shifts_v2 = np.zeros((n_tot, 2), dtype=np.float32)
    rots_v2 = np.zeros(n_tot, dtype=np.float32)
    peaks_v2 = np.zeros(n_tot, dtype=np.float32)

    print("Re-aligning 8145 frames with calibrated V2 rotation...")
    ta = time.time()
    for gi in good_idx:
        dq = float(tbl["q_deg"][gi] - q_ref)
        ang = float(slope_a * dq + intercept_b)
        rots_v2[gi] = ang
        g = green_half_gpu(mm[gi], float(tbl["bg_g1"][gi]), float(tbl["bg_g2"][gi]))
        gr = cp_ndi.rotate(g, ang, reshape=False, order=1, mode="constant", cval=0.0) if abs(ang) > 1e-4 else g
        dx_h, dy_h, pk = phase_corr_shift(ref_fft_conj, gr, win, bp)
        shifts_v2[gi, 0] = dx_h * 2.0
        shifts_v2[gi, 1] = dy_h * 2.0
        peaks_v2[gi] = pk

    ok_v2 = (tbl["good_trans"] > 0.5) & (peaks_v2 > 0.08) & (np.abs(shifts_v2[:, 0]) < 50.0) & (np.abs(shifts_v2[:, 1]) < 50.0)
    v1_med_pk = float(np.median(al["peaks"][al["ok_align"]]))
    v2_med_pk = float(np.median(peaks_v2[ok_v2]))
    print(f"V2 align done in {time.time()-ta:.1f}s | QC pass={ok_v2.sum()} | median corr peak: V1={v1_med_pk:.4f} -> V2={v2_med_pk:.4f}")

    # Save V2 alignment manifest for Rust SER export (top 2500 RAW-002 chronological!)
    v2_ok = np.where(ok_v2 & (tbl["video_id"] == 2))[0]
    v2_by_q = v2_ok[np.argsort(tbl["q_score"][v2_ok])[::-1]]
    all_ok = np.where(ok_v2)[0]
    all_by_q = all_ok[np.argsort(tbl["q_score"][all_ok])[::-1]]

    man_v2 = os.path.join(WORK, "analysis", "alignment_manifest_v2_top2500.csv")
    with open(man_v2, "w", encoding="utf-8") as f:
        f.write("global_idx,dx,dy,rot_deg,bg_g1,bg_r,bg_b,bg_g2\n")
        for gi in np.sort(v2_by_q[:2500]):
            f.write(f"{int(gi)},{shifts_v2[gi,0]:.4f},{shifts_v2[gi,1]:.4f},{rots_v2[gi]:.5f},{tbl['bg_g1'][gi]:.4f},{tbl['bg_r'][gi]:.4f},{tbl['bg_b'][gi]:.4f},{tbl['bg_g2'][gi]:.4f}\n")

    # 3. Re-stack V2 winners: RAW-002 top 15% MAP 7x7 2x AND ALL (RAW-001+RAW-002) top 20% MAP 7x7 2x!
    m_v2 = v2_by_q[:int(0.15 * len(v2_by_q))]
    w_v2 = (np.clip(tbl["q_score"][m_v2], 0.05, 1.0) ** 2).astype(np.float32)
    print(f"Stacking V2 raw002_top15_map_v2_2x (N={len(m_v2)})...")
    stk_v2_r2 = cp.asnumpy(map_stack_gpu(mm, tbl, m_v2, shifts_v2[m_v2], rots_v2[m_v2], w_v2, scale=2, patch_n=7))

    m_all = all_by_q[:int(0.20 * len(all_by_q))]
    w_all = (np.clip(tbl["q_score"][m_all], 0.05, 1.0) ** 2).astype(np.float32)
    print(f"Stacking V2 all_top20_map_v2_2x (N={len(m_all)})...")
    stk_v2_all = cp.asnumpy(map_stack_gpu(mm, tbl, m_all, shifts_v2[m_all], rots_v2[m_all], w_all, scale=2, patch_n=7))

    # Measure limb PSF FWHM vs V1!
    psf_v1 = measure_limb_psf_fwhm(fits.getdata(os.path.join(OUT_DIR, "lunar_2x_linear_science.fits"))[1], PLATE_1X / 2.0)
    psf_v2_r2 = measure_limb_psf_fwhm(stk_v2_r2[1], PLATE_1X / 2.0)
    psf_v2_all = measure_limb_psf_fwhm(stk_v2_all[1], PLATE_1X / 2.0)
    print(f"PSF FWHM V1 raw002_top15_map_2x: {psf_v1}")
    print(f"PSF FWHM V2 raw002_top15_map_2x: {psf_v2_r2}")
    print(f"PSF FWHM V2 all_top20_map_2x:    {psf_v2_all}")

    # Pick overall sharpest between V2 RAW-002 and V2 ALL
    best_label, best_arr, best_psf = (
        ("all_top20_map_v2_2x", stk_v2_all, psf_v2_all)
        if (psf_v2_all["limb_fwhm_median_arcsec"] <= psf_v2_r2["limb_fwhm_median_arcsec"])
        else ("raw002_top15_map_v2_2x", stk_v2_r2, psf_v2_r2)
    )
    best_wb, wb_gains = white_balance_highlands(best_arr)

    # Save V2 linear science FITS
    hdu = fits.PrimaryHDU(best_wb.astype(np.float32))
    hdu.header["TELESCOP"] = "ZWO Seestar S30 Pro"
    hdu.header["PIXSCALE"] = round(PLATE_1X / 2.0, 5)
    hdu.header["STACKSRC"] = best_label
    hdu.header["ROTSLOPE"] = round(slope_a, 6)
    hdu.header["ROTBIAS"] = round(intercept_b, 6)
    hdu.writeto(os.path.join(V2_DIR, "lunar_v2_linear_science.fits"), overwrite=True)

    # 4. AstroSurface-style Multi-Scale À Trous Wavelet Sharpening Suite!
    fwhm_b = best_psf["limb_fwhm_median_arcsec"]
    sigma_rl = float(np.clip((fwhm_b / (PLATE_1X / 2.0)) / 2.355 * 0.55, 0.75, 1.35))

    rl_16 = run_rl_deconv(best_wb, sigma_px=sigma_rl, iters=16)
    # Pure AstroSurface-style wavelets (5 dyadic layers: 1-2px, 2-4px, 4-8px, 8-16px, 16-32px)
    wav_balanced = astrosurface_wavelet_sharpen(
        best_wb,
        gains=[2.2, 2.0, 1.5, 1.15, 1.0],
        noise_thresh_sigmas=[2.5, 2.0, 1.2, 0.5, 0.0],
        hl_protect=True,
    )
    wav_crisp = astrosurface_wavelet_sharpen(
        best_wb,
        gains=[3.2, 2.8, 1.9, 1.25, 1.0],
        noise_thresh_sigmas=[2.8, 2.2, 1.4, 0.6, 0.0],
        hl_protect=True,
    )
    # Hybrid: Gentle RL (8 iter, restores optical PSF) + Moderate AstroSurface Wavelets (pops micro-relief!)
    rl_8 = run_rl_deconv(best_wb, sigma_px=sigma_rl, iters=8)
    hybrid_rl_wav = astrosurface_wavelet_sharpen(
        rl_8,
        gains=[2.0, 1.8, 1.4, 1.15, 1.0],
        noise_thresh_sigmas=[3.0, 2.2, 1.4, 0.6, 0.0],
        hl_protect=True,
    )

    # Save standalone full-resolution PNGs
    save_rgb_png(os.path.join(V2_DIR, "01_v2_linear_2x.png"), best_wb, vmax_pct=99.9, gamma=1.12)
    save_rgb_png(os.path.join(V2_DIR, "02_v2_rl16_2x.png"), rl_16, vmax_pct=99.85, gamma=1.15)
    save_rgb_png(os.path.join(V2_DIR, "03_v2_wavelet_balanced_2x.png"), wav_balanced, vmax_pct=99.85, gamma=1.12)
    save_rgb_png(os.path.join(V2_DIR, "04_v2_wavelet_crisp_2x.png"), wav_crisp, vmax_pct=99.82, gamma=1.14)
    save_rgb_png(os.path.join(V2_DIR, "05_v2_hybrid_rl_wavelet_2x.png"), hybrid_rl_wav, vmax_pct=99.82, gamma=1.14)

    # Wavelet-enhanced Mineral Moon (flat illumination, clean black sky!)
    flat_h, flat_mask = lommel_seeliger_approx(hybrid_rl_wav)
    min_wav = make_mineral_moon(flat_h, flat_mask, sat_boost=4.8)
    save_rgb_png(os.path.join(V2_DIR, "06_v2_mineral_hybrid_2x.png"), min_wav, vmax_pct=99.85, gamma=1.08)

    # Measure background noise sigma & check halo ringing (p99.99 / p99.5) on sky margin for quantitative honesty!
    def check_noise_and_halo(arr):
        g = arr[1]
        sky = g[:120, :120]
        return round(float(np.std(sky)), 4), round(float(np.max(g[flat_mask]) / np.percentile(g[flat_mask], 99.5)), 3)

    methods = {
        "linear_v2": best_wb,
        "rl_16": rl_16,
        "wavelet_balanced": wav_balanced,
        "wavelet_crisp": wav_crisp,
        "hybrid_rl_wavelet": hybrid_rl_wav,
    }
    stats_sharpen = {}
    for k, a in methods.items():
        s_sky, h_rat = check_noise_and_halo(a)
        stats_sharpen[k] = {"sky_noise_std": s_sky, "hl_ratio_max_p995": h_rat}

    # Build 2x4 visual comparison grid (full disk + crisp zoomed crater crop!)
    g_ref = hybrid_rl_wav[1]
    crop_sz = 260
    best_var, best_cy, best_cx = -1.0, 704, 704
    for cy in range(420, 980, 40):
        for cx in range(420, 980, 40):
            patch = g_ref[cy - crop_sz // 2:cy + crop_sz // 2, cx - crop_sz // 2:cx + crop_sz // 2]
            if float(np.mean(patch > 20.0)) > 0.75:
                lv = float(np.var(np.diff(patch, axis=0))) + float(np.var(np.diff(patch, axis=1)))
                if lv > best_var:
                    best_var, best_cy, best_cx = lv, cy, cx
    sl = (slice(best_cy - crop_sz // 2, best_cy + crop_sz // 2), slice(best_cx - crop_sz // 2, best_cx + crop_sz // 2))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.05, hspace=0.14, left=0.02, right=0.98, top=0.91, bottom=0.03)
    panels = [
        (f"V2 Linear ({best_label})\nFWHM={best_psf['limb_fwhm_median_arcsec']:.2f}\"", to_disp(best_wb)),
        (f"Pure RL Deconv (16 it)\nσ={sigma_rl:.2f} px", to_disp(rl_16, vmax_pct=99.85, gamma=1.15)),
        ("AstroSurface Wavelets\n(Balanced, 5 layers)", to_disp(wav_balanced, vmax_pct=99.85, gamma=1.12)),
        ("Hybrid: RL (8 it) + Wavelets\n(Highlight-protected)", to_disp(hybrid_rl_wav, vmax_pct=99.82, gamma=1.14)),
    ]
    c = best_wb.shape[1] // 2
    mb = 640
    for i, (title, im) in enumerate(panels):
        axes[0, i].imshow(im[c - mb:c + mb, c - mb:c + mb])
        axes[0, i].set_title(title, fontsize=10, pad=6)
        axes[0, i].axis("off")
        if i in (0, 3):
            rect = plt.Rectangle((sl[1].start - (c - mb), sl[0].start - (c - mb)), crop_sz, crop_sz, fill=False, edgecolor="#00e5ff", lw=1.3)
            axes[0, i].add_patch(rect)
        axes[1, i].imshow(im[sl])
        axes[1, i].set_title(f"Zoom {crop_sz}×{crop_sz} px ({crop_sz * PLATE_1X / 2 / 60:.1f}′)", fontsize=9, pad=4)
        axes[1, i].axis("off")
    fig.suptitle(f"V2 Sharpening Comparison — Calibrated Alt-Az Rotation (RMSE {rot_cal_info['rmse_before_deg']:.3f}° → {rot_cal_info['rmse_after_deg']:.3f}°)", fontsize=12)
    fig.savefig(os.path.join(V2_DIR, "comparison_v2_sharpening.png"), dpi=160)
    plt.close(fig)

    report_v2 = {
        "best_v2_stack": best_label,
        "v1_median_corr_peak": round(v1_med_pk, 5),
        "v2_median_corr_peak": round(v2_med_pk, 5),
        "psf_v1_raw002_top15_map": psf_v1,
        "psf_v2_raw002_top15_map": psf_v2_r2,
        "psf_v2_all_top20_map": psf_v2_all,
        "rotation_calibration": rot_cal_info,
        "sharpen_noise_and_halo": stats_sharpen,
        "rl_sigma_px": round(sigma_rl, 3),
        "wb_gains": wb_gains,
        "total_v2_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(V2_DIR, "v2_report.json"), "w", encoding="utf-8") as f:
        json.dump(report_v2, f, indent=2)
    print(f"\nDONE V2 in {report_v2['total_v2_s']}s -> {V2_DIR}")


if __name__ == "__main__":
    main()
