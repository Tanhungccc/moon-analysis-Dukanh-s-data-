import json
import os
import time
import numpy as np
import cupy as cp
from cupyx.scipy import ndimage as cp_ndi
from astropy.io import fits
from scipy.ndimage import gaussian_filter, map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, r"d:\Radio Telescope\lunar_20261225")
from v3_local_ap_stack import (
    load_table, malvar_g_only_gpu, make_global_bp, align_single_shift,
    stack_global_malvar_2x, compute_frc, ROI_BIN, TABLE_CSV, V2_REPORT, ROI_SIZE, PLATE_2X,
)
from v3_deconv_and_compare import (
    make_moffat_psf, build_sharp_luma, apply_luma_to_rgb, wiener_deconv_2d,
    rl_damped_luma, wavelet_luma_astrosurface, unsharp_mid_contrast,
    RAYLEIGH_ARCSEC, DAWES_ARCSEC,
)

WORK = r"D:\tmp\lunar_stack_20261225"
V3_DIR = r"d:\Radio Telescope\lunar_20261225\outputs\v3"
V2_DIR = r"d:\Radio Telescope\lunar_20261225\outputs\v2"
AUDIT_DIR = os.path.join(V3_DIR, "audit")
os.makedirs(AUDIT_DIR, exist_ok=True)


def audit_outliers_100_130s(tbl):
    t = tbl["t_rel_s"]
    m_win = (t >= 95.0) & (t <= 145.0)
    idx_w = np.where(m_win)[0]
    vid = tbl["video_id"][idx_w]
    f_g = tbl["disk_mean_g"][idx_w]
    gt = tbl["good_trans"][idx_w] > 0.5
    rv = tbl["roi_valid"][idx_w] > 0.5
    cy = tbl["cy"][idx_w]
    cx = tbl["cx"][idx_w]
    qs = tbl["q_score"][idx_w]
    sky_o = tbl["sky_outlier_cnt"][idx_w]

    # Identify exact spike frames (disk_mean_g > 95 or < 55) & cy jump (> 50 px from median)
    v1_m = (tbl["video_id"] == 1) & (tbl["roi_valid"] > 0.5)
    med_cy1 = float(np.median(tbl["cy"][v1_m]))
    med_cx1 = float(np.median(tbl["cx"][v1_m]))

    m_100_130 = (t >= 100.0) & (t <= 130.0)
    i_100 = np.where(m_100_130)[0]
    n_total = int(len(i_100))
    n_roi_ok = int((tbl["roi_valid"][i_100] > 0.5).sum())
    n_good_tr = int((tbl["good_trans"][i_100] > 0.5).sum())
    n_flux_hi = int((tbl["disk_mean_g"][i_100] > 95.0).sum())
    n_flux_lo = int((tbl["disk_mean_g"][i_100] < 55.0).sum())
    n_cy_jump = int((np.abs(tbl["cy"][i_100] - med_cy1) > 40.0).sum())
    # Check if any 100-130s frames were inside V2 all_top20 (q >= p80 of good_trans)
    gt_all = tbl["good_trans"] > 0.5
    q_thr_v2 = float(np.percentile(tbl["q_score"][gt_all], 80.0))
    n_in_v2_top20 = int(((tbl["good_trans"][i_100] > 0.5) & (tbl["q_score"][i_100] >= q_thr_v2)).sum())
    # Check how many RAW-001 frames overall entered V2 top20 vs V3 (RAW-002 only!)
    n_raw1_in_v2_t20 = int(((tbl["video_id"] == 1) & gt_all & (tbl["q_score"] >= q_thr_v2)).sum())

    # Plot diagnostic timeseries
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.2), sharex=True, facecolor="#FFFFFF")
    ax1, ax2, ax3 = axes
    ok_w = gt & (vid == 1)
    bad_w = (~gt) & (vid == 1)
    v2_w = (vid == 2)
    ax1.scatter(t[idx_w][ok_w], f_g[ok_w], s=10, color="#1f77b4", alpha=0.8, label="RAW-001 kept (good_trans)")
    ax1.scatter(t[idx_w][bad_w], f_g[bad_w], s=14, color="#d62728", alpha=0.9, marker="x", label="RAW-001 rejected")
    ax1.scatter(t[idx_w][v2_w], f_g[v2_w], s=10, color="#2ca02c", alpha=0.8, label="RAW-002 start")
    ax1.axvspan(100, 130, color="#ffeb99", alpha=0.25, label="Window 100–130 s")
    ax1.set_ylabel("disk_mean_g (ADU)")
    ax1.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax1.set_title("Audit of Outlier Frames Around 100–130 s (RAW-001 End → RAW-002 Start)")

    ax2.scatter(t[idx_w][ok_w], cy[ok_w] - med_cy1, s=10, color="#1f77b4", alpha=0.8)
    ax2.scatter(t[idx_w][bad_w], cy[bad_w] - med_cy1, s=14, color="#d62728", alpha=0.9, marker="x")
    ax2.axvspan(100, 130, color="#ffeb99", alpha=0.25)
    ax2.set_ylabel("Δcy vs RAW-001 med (px)")

    ax3.scatter(t[idx_w][ok_w], qs[ok_w], s=10, color="#1f77b4", alpha=0.8, label="RAW-001 kept")
    ax3.scatter(t[idx_w][bad_w], qs[bad_w], s=14, color="#d62728", alpha=0.9, marker="x", label="RAW-001 rejected")
    ax3.axhline(q_thr_v2, color="#444", ls="--", lw=1.0, label=f"V2 all_top20 cutoff (q={q_thr_v2:.3f})")
    ax3.axvspan(100, 130, color="#ffeb99", alpha=0.25)
    ax3.set_ylabel("q_score")
    ax3.set_xlabel("Time since 2026-12-25T15:31:44.27Z (s)")
    ax3.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(AUDIT_DIR, "outliers_100_130s_check.png"), dpi=150)
    plt.close(fig)

    out = {
        "window_s": [100.0, 130.0],
        "n_total": n_total,
        "n_roi_valid": n_roi_ok,
        "n_good_trans": n_good_tr,
        "n_rejected": n_total - n_good_tr,
        "n_flux_gt_95": n_flux_hi,
        "n_flux_lt_55": n_flux_lo,
        "n_cy_jump_gt_40px": n_cy_jump,
        "n_sky_outliers_sum": int(tbl["sky_outlier_cnt"][i_100].sum()),
        "n_100_130s_in_v2_top20": n_in_v2_top20,
        "n_raw001_total_in_v2_top20": n_raw1_in_v2_t20,
        "n_100_130s_in_v3b_raw002_only": 0,
        "max_disk_mean_g_100_130": round(float(tbl["disk_mean_g"][i_100].max()), 2),
        "max_flux_kept_100_130": round(float(tbl["disk_mean_g"][i_100][tbl["good_trans"][i_100] > 0.5].max()), 2) if n_good_tr > 0 else None,
        "q_score_kept_max_100_130": round(float(tbl["q_score"][i_100][tbl["good_trans"][i_100] > 0.5].max()), 4) if n_good_tr > 0 else None,
        "v2_top20_q_threshold": round(q_thr_v2, 4),
    }
    print("[AUDIT 1] Outliers 100-130s:", out)
    return out


def validate_rotation_holdout(mm, tbl, v2r):
    rc = v2r["rotation_calibration"]
    orig_samples = rc["samples"]
    orig_gis = set(int(s["gi"]) for s in orig_samples)
    slope_a = float(rc["fit_slope_a"])
    intercept_b = float(rc["fit_intercept_b_deg"])
    ref_idx = 6987
    q_ref = float(tbl["q_deg"][ref_idx])

    # A. 5-fold chronological block CV on original 30 inliers (excluding ref_idx exact zero)
    pts = [(float(s["dq_deg"]), float(s["theta_emp_deg"]), float(s["t_rel_s"])) for s in orig_samples if s["peak"] > 0.35 and int(s["gi"]) != ref_idx]
    dq_o = np.array([p[0] for p in pts])
    th_o = np.array([p[1] for p in pts])
    coef0 = np.polyfit(dq_o, th_o, 1)
    mad0 = 1.4826 * np.median(np.abs(th_o - np.polyval(coef0, dq_o)))
    inl = np.abs(th_o - np.polyval(coef0, dq_o)) <= max(2.5 * mad0, 0.04)
    dq_o, th_o = dq_o[inl], th_o[inl]
    folds = np.array_split(np.arange(len(dq_o)), 5)
    cv_res_cal, cv_res_eph = [], []
    for k in range(5):
        val = folds[k]
        trn = np.setdiff1d(np.arange(len(dq_o)), val)
        cf = np.polyfit(dq_o[trn], th_o[trn], 1)
        cv_res_cal.extend((th_o[val] - np.polyval(cf, dq_o[val])).tolist())
        cv_res_eph.extend((th_o[val] - dq_o[val]).tolist())
    cv_rmse_cal = float(np.sqrt(np.mean(np.square(cv_res_cal))))
    cv_rmse_eph = float(np.sqrt(np.mean(np.square(cv_res_eph))))

    # B. Measure 18 BRAND-NEW independent holdout sharp frames (NOT in orig_gis!) using Malvar G + cubic rotation!
    valid = np.where((tbl["good_trans"] > 0.5) & (tbl["q_score"] > 0.40))[0]
    valid = np.array([int(i) for i in valid if int(i) not in orig_gis and int(i) != ref_idx])
    t_v = tbl["t_rel_s"][valid]
    edges = np.linspace(t_v.min(), t_v.max(), 19)
    picks = []
    for i in range(18):
        m = valid[(t_v >= edges[i]) & (t_v < edges[i + 1])]
        if len(m) > 0:
            picks.append(int(m[np.argmax(tbl["q_score"][m])]))
    picks = sorted(set(picks))

    win_g, bp_g = make_global_bp(ROI_SIZE)
    ref_g = malvar_g_only_gpu(mm[ref_idx], tbl["bg_g1"][ref_idx], tbl["bg_r"][ref_idx], tbl["bg_b"][ref_idx], tbl["bg_g2"][ref_idx])
    ref_fc = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win_g) * bp_g)

    rows = []
    for gi in picks:
        dq = float(tbl["q_deg"][gi] - q_ref)
        pred_v2 = slope_a * dq + intercept_b
        g = malvar_g_only_gpu(mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi])
        # Coarse scan around pred_v2 ± 0.40 deg (step 0.05 deg)
        angs = np.linspace(pred_v2 - 0.40, pred_v2 + 0.40, 17)
        pks = []
        for a in angs:
            gr = cp_ndi.rotate(g, float(a), reshape=False, order=1, mode="constant", cval=0.0)
            _, _, pk = align_single_shift(ref_fc, gr, win_g, bp_g)
            pks.append(pk)
        pks = np.array(pks)
        bi = int(np.argmax(pks))
        best_a = float(angs[bi])
        # Fine cubic-spline scan around best_a ± 0.08 deg (step 0.02 deg)
        angs2 = np.linspace(best_a - 0.08, best_a + 0.08, 9)
        pks2 = []
        for a in angs2:
            gr = cp_ndi.rotate(g, float(a), reshape=False, order=3, mode="constant", cval=0.0)
            _, _, pk = align_single_shift(ref_fc, gr, win_g, bp_g)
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
            "t_rel_s": round(float(tbl["t_rel_s"][gi]), 2),
            "dq_deg": round(dq, 5),
            "pred_v2_deg": round(pred_v2, 5),
            "theta_emp_deg": round(fine_a, 5),
            "err_eph_deg": round(fine_a - dq, 5),
            "err_cal_deg": round(fine_a - pred_v2, 5),
            "peak": round(float(pks2[bi2]), 4),
        })

    err_eph = np.array([r["err_eph_deg"] for r in rows])
    err_cal = np.array([r["err_cal_deg"] for r in rows])
    rmse_h_eph = float(np.sqrt(np.mean(err_eph ** 2)))
    rmse_h_cal = float(np.sqrt(np.mean(err_cal ** 2)))
    max_h_cal = float(np.max(np.abs(err_cal)))
    max_h_eph = float(np.max(np.abs(err_eph)))

    # Plot holdout residuals vs time
    fig, ax = plt.subplots(figsize=(9.5, 4.6), facecolor="#FFFFFF")
    t_h = np.array([r["t_rel_s"] for r in rows])
    ax.axhline(0.0, color="#666", ls="--", lw=1.0)
    ax.plot(t_h, err_eph, "o-", color="#d62728", ms=5.5, lw=1.0, alpha=0.85, label=f"Pure ephemeris Δq (holdout RMSE={rmse_h_eph:.4f}°, max={max_h_eph:.4f}°)")
    ax.plot(t_h, err_cal, "s-", color="#2ca02c", ms=5.5, lw=1.2, alpha=0.95, label=f"V2 calibrated model (holdout RMSE={rmse_h_cal:.4f}°, max={max_h_cal:.4f}°)")
    ax.set_xlabel("Time since 2026-12-25T15:31:44.27Z (s)")
    ax.set_ylabel("Independent Holdout Residual (deg)")
    ax.set_title(f"Independent Out-of-Sample Rotation Validation (n={len(rows)} new frames, Malvar G cubic scan)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(AUDIT_DIR, "rotation_holdout_validation.png"), dpi=150)
    plt.close(fig)

    out = {
        "cv_5fold_n_inliers": int(len(dq_o)),
        "cv_5fold_rmse_eph_deg": round(cv_rmse_eph, 5),
        "cv_5fold_rmse_cal_deg": round(cv_rmse_cal, 5),
        "holdout_n_frames": len(rows),
        "holdout_n_raw001": sum(1 for r in rows if r["vid"] == 1),
        "holdout_n_raw002": sum(1 for r in rows if r["vid"] == 2),
        "holdout_rmse_eph_deg": round(rmse_h_eph, 5),
        "holdout_rmse_cal_deg": round(rmse_h_cal, 5),
        "holdout_max_abs_eph_deg": round(max_h_eph, 5),
        "holdout_max_abs_cal_deg": round(max_h_cal, 5),
        "holdout_limb_rmse_px_1x": round(float(271.0 * np.radians(rmse_h_cal)), 3),
        "samples": rows,
    }
    print(f"[AUDIT 2] Rotation CV/Holdout: CV_RMSE={cv_rmse_eph:.4f}°->{cv_rmse_cal:.4f}° | Holdout(n={len(rows)}) RMSE={rmse_h_eph:.4f}°->{rmse_h_cal:.4f}° (max={max_h_cal:.4f}°, limb={out['holdout_limb_rmse_px_1x']:.3f} px 1x)")
    return out


def compute_rigorous_frc(mm, tbl, v2r):
    rc = v2r["rotation_calibration"]
    sa, ib = float(rc["fit_slope_a"]), float(rc["fit_intercept_b_deg"])
    v2_good = np.where((tbl["video_id"] == 2) & (tbl["good_trans"] > 0.5))[0]
    ref_idx = int(v2_good[np.argmax(tbl["q_score"][v2_good])])
    q_ref = float(tbl["q_deg"][ref_idx])

    win_g, bp_g = make_global_bp(ROI_SIZE)
    ref_g = malvar_g_only_gpu(mm[ref_idx], tbl["bg_g1"][ref_idx], tbl["bg_r"][ref_idx], tbl["bg_b"][ref_idx], tbl["bg_g2"][ref_idx])
    ref_fc = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win_g) * bp_g)

    v2_by_q = v2_good[np.argsort(tbl["q_score"][v2_good])[::-1][:1040]]
    # Pre-align & store ONLY G channel half-stacks for ultra-fast bootstrap!
    shifts = np.zeros((len(tbl["global_idx"]), 2), dtype=np.float32)
    rots = np.zeros(len(tbl["global_idx"]), dtype=np.float32)
    for gi in v2_by_q:
        ang = float(sa * (tbl["q_deg"][gi] - q_ref) + ib)
        rots[gi] = ang
        g = malvar_g_only_gpu(mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi])
        gr = cp_ndi.rotate(g, ang, reshape=False, order=1, mode="constant", cval=0.0) if abs(ang) > 1e-4 else g
        dx, dy, _ = align_single_shift(ref_fc, gr, win_g, bp_g)
        shifts[gi] = [dx, dy]

    ws = (np.clip(tbl["q_score"][v2_by_q], 0.05, 1.0) ** 2).astype(np.float32)
    # 1. Temporally independent split (earlier half vs later half of median timestamp!)
    t_sel = tbl["t_rel_s"][v2_by_q]
    t_med = float(np.median(t_sel))
    m_early = t_sel <= t_med
    m_late = ~m_early
    g_early = cp.asnumpy(stack_global_malvar_2x(mm, tbl, v2_by_q[m_early], shifts, rots, ws[m_early])[1])
    g_late = cp.asnumpy(stack_global_malvar_2x(mm, tbl, v2_by_q[m_late], shifts, rots, ws[m_late])[1])

    # 2. Even/odd quality-rank split
    g_ev = cp.asnumpy(stack_global_malvar_2x(mm, tbl, v2_by_q[0::2], shifts, rots, ws[0::2])[1])
    g_od = cp.asnumpy(stack_global_malvar_2x(mm, tbl, v2_by_q[1::2], shifts, rots, ws[1::2])[1])

    # 3. 12 random independent 50/50 splits grouped into 20-frame (~1.7 s) temporal blocks (fixes adjacent-frame seeing correlation!)
    order_t = np.argsort(t_sel)
    blocks = np.array_split(order_t, 52)  # ~20 frames each
    rng = np.random.default_rng(20261225)
    # Precompute block sums on CPU? Better: stack 10 GPU block-pairs (fast: ~4s per split -> 40s for 10 seeds? Or cache 10-block GPU? 52*1408*1408*4 = 412 MB RAM -> INSTANT!)
    t_b = time.time()
    blk_imgs = []
    blk_ws = []
    for blk in blocks:
        gi_b = v2_by_q[blk]
        w_b = ws[blk]
        # Stack only Green plane using stack_global_malvar_2x -> extract [1]
        sb = cp.asnumpy(stack_global_malvar_2x(mm, tbl, gi_b, shifts, rots, w_b)[1])
        blk_imgs.append(sb)
        blk_ws.append(float(w_b.sum()))
    blk_imgs = np.stack(blk_imgs, axis=0)  # (52, 1408, 1408) ~412 MB
    blk_ws = np.array(blk_ws, dtype=np.float32)
    print(f"  [FRC] Cached 52 temporal blocks in {time.time()-t_b:.1f}s")

    c, hw = 704, 520
    sl = (slice(c - hw, c + hw), slice(c - hw, c + hw))
    freqs, frc_eo, c143_eo, c05_eo = compute_frc(g_ev[sl], g_od[sl])
    _, frc_el, c143_el, c05_el = compute_frc(g_early[sl], g_late[sl])

    n_boot = 20
    frc_boots = []
    c143_boots, c05_boots = [], []
    for _ in range(n_boot):
        perm = rng.permutation(len(blocks))
        a_i, b_i = perm[:26], perm[26:]
        img_a = np.tensordot(blk_ws[a_i], blk_imgs[a_i], axes=([0], [0])) / blk_ws[a_i].sum()
        img_b = np.tensordot(blk_ws[b_i], blk_imgs[b_i], axes=([0], [0])) / blk_ws[b_i].sum()
        _, fb, f143, f05 = compute_frc(img_a[sl], img_b[sl])
        frc_boots.append(fb)
        c143_boots.append(f143)
        c05_boots.append(f05)
    frc_boots = np.array(frc_boots)
    frc_mean = frc_boots.mean(axis=0)
    frc_std = frc_boots.std(axis=0)

    # Check V2 curve explicitly: does it cross 0.143 before Nyquist?
    fv2 = np.load(os.path.join(WORK, "stacks", "frc_raw002_top15_map_2x.npz"))
    v2_min_after_005 = float(fv2["frc"][int(0.05 * len(fv2["frc"])):].min())

    # Plot rigorous FRC comparison with uncertainty band!
    fig, ax = plt.subplots(figsize=(9.8, 5.4), facecolor="#FFFFFF")
    xf = freqs / (2.0 * PLATE_2X)
    x2 = fv2["freqs"] / (2.0 * float(fv2["pix_arcsec"]))
    ax.plot(x2, fv2["frc"], color="#d62728", ls="--", lw=1.3, alpha=0.85,
            label=f"V2 Drizzle 2× (MAP; min FRC={v2_min_after_005:.2f}, chưa cắt 0,143)")
    ax.fill_between(xf, frc_mean - frc_std, frc_mean + frc_std, color="#1f77b4", alpha=0.20,
                    label="V3 block-bootstrap 1σ (20 lượt, 52 block ~1,7 s)")
    ax.plot(xf, frc_mean, color="#1f77b4", lw=1.9,
            label=f"V3 block-bootstrap mean [0,5={np.mean(c05_boots):.3f}±{np.std(c05_boots):.3f}, 0,143={np.mean(c143_boots):.3f}±{np.std(c143_boots):.3f} Nyq]")
    ax.plot(xf, frc_el, color="#ff7f0e", ls="-.", lw=1.5,
            label=f"V3 early vs late (độc lập thời gian; N={int(m_early.sum())}/{int(m_late.sum())})")
    ax.axhline(0.143, color="#555", ls=":", lw=1.0, label="Ngưỡng FRC = 0,143")
    ax.axhline(0.500, color="#999", ls=":", lw=0.8, label="Ngưỡng FRC = 0,500")
    ax.axvline(1.0 / RAYLEIGH_ARCSEC, color="#2ca02c", ls="-.", lw=1.1, label=f"Rayleigh 30mm (550nm): 1/{RAYLEIGH_ARCSEC:.2f}″")
    ax.axvline(1.0 / DAWES_ARCSEC, color="#9467bd", ls=":", lw=1.1, label=f"Dawes 30mm: 1/{DAWES_ARCSEC:.2f}″")
    ax.set_xlim(0.0, 0.275)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Spatial frequency (cycles / arcsec)")
    ax.set_ylabel("Split-Half Fourier Ring Correlation (FRC)")
    ax.set_title("Rigorous Split-Half FRC with Temporal-Block Independence & Bootstrap Uncertainty (RAW-002 Top 15%)")
    ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=7.6, loc=(0.015, 0.20))
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(AUDIT_DIR, "frc_rigorous_bootstrap.png"), dpi=160)
    plt.close(fig)

    out = {
        "split_scheme": "52 temporal blocks (~1.7s each) randomly partitioned 26/26 across 20 seeds (seed=20261225), plus chronological early-vs-late split",
        "sampling_limit_2x_nyq_arcsec": round(2.0 * PLATE_2X, 3),
        "otf_cutoff_550nm_arcsec": round(1.0 / ((0.030 / 550e-9) / 206265.0), 3),
        "v2_min_frc_after_005_nyq": round(v2_min_after_005, 4),
        "v2_crossed_0143_before_nyq": bool(v2_min_after_005 < 0.143),
        "v3_even_odd_cut05_nyq": round(c05_eo, 4),
        "v3_even_odd_cut0143_nyq": round(c143_eo, 4),
        "v3_early_late_n": [int(m_early.sum()), int(m_late.sum())],
        "v3_early_late_cut05_nyq": round(c05_el, 4),
        "v3_early_late_cut0143_nyq": round(c143_el, 4),
        "v3_block_boot_20_cut05_nyq": [round(float(np.mean(c05_boots)), 4), round(float(np.std(c05_boots)), 4)],
        "v3_block_boot_20_cut0143_nyq": [round(float(np.mean(c143_boots)), 4), round(float(np.std(c143_boots)), 4)],
        "v3_block_boot_res05_arcsec": [round(2.0 * PLATE_2X / float(np.mean(c05_boots)), 3), round(2.0 * PLATE_2X * float(np.std(c05_boots)) / (float(np.mean(c05_boots)) ** 2), 3)],
        "v3_block_boot_res0143_arcsec": [round(2.0 * PLATE_2X / float(np.mean(c143_boots)), 3), round(2.0 * PLATE_2X * float(np.std(c143_boots)) / (float(np.mean(c143_boots)) ** 2), 3)],
    }
    print("[AUDIT 3] Rigorous FRC:", out)
    return out


def audit_matched_crops_and_ringing():
    # Load EXACT linear FITS for V2 & V3 so EVERY column uses IDENTICAL percentile stretch & gamma!
    v2_lin = fits.getdata(os.path.join(V2_DIR, "lunar_v2_linear_science.fits")).astype(np.float32)
    v3_lin = fits.getdata(os.path.join(V3_DIR, "lunar_v3_linear_science.fits")).astype(np.float32)
    # Subtract V2 corner sky residual for fair black level matching
    for c in range(3):
        v2_lin[c] = np.clip(v2_lin[c] - float(np.median(v2_lin[c, 10:120, 10:120])), 0.0, None)

    L_lin = build_sharp_luma(v3_lin, 0.78, 0.22)
    L_wie = wiener_deconv_2d(L_lin, make_moffat_psf(2.50, 2.5, 25), k_reg=0.0045)
    L_wie = np.clip((L_lin - 1.5) / 5.0, 0.0, 1.0) * L_wie + (1.0 - np.clip((L_lin - 1.5) / 5.0, 0.0, 1.0)) * L_lin
    L_rl18 = rl_damped_luma(L_lin, make_moffat_psf(2.30, 2.5, 21), iters=18)
    L_rl16 = rl_damped_luma(L_lin, make_moffat_psf(2.35, 2.5, 21), iters=16)
    L_bal = wavelet_luma_astrosurface(L_rl16, [1.9, 2.1, 1.5, 1.15, 1.0], [3.2, 2.4, 1.4, 0.6, 0.0], True, 0.80)
    L_rl22 = rl_damped_luma(L_lin, make_moffat_psf(2.45, 2.5, 21), iters=22)
    L_crisp = unsharp_mid_contrast(
        wavelet_luma_astrosurface(L_rl22, [2.1, 2.5, 1.85, 1.25, 1.0], [3.5, 2.6, 1.5, 0.7, 0.0], True, 0.78),
        sigma=7.5, amount=0.20,
    )
    # Also rebuild V3 Hero (already saved in FITS)
    v3_hero = fits.getdata(os.path.join(V3_DIR, "lunar_v3_hero_science.fits")).astype(np.float32)

    # Shared EXACT display stretch derived from V3 Linear ONLY (fixes unequal brightness criticism!)
    ref_g = v3_lin[1]
    shared_lo = 0.0
    shared_hi = float(np.percentile(ref_g[ref_g > 15.0], 99.85))
    shared_gamma = 1.15

    def disp_matched(rgb):
        im = np.transpose(rgb, (1, 2, 0))
        return np.clip((im - shared_lo) / (shared_hi - shared_lo), 0.0, 1.0) ** (1.0 / shared_gamma)

    models = [
        ("V2 Linear\n(Drizzle 2×)", v2_lin),
        ("V3 Linear\n(AP48+Malvar)", v3_lin),
        ("V3 Wiener\n(Moffat OTF)", apply_luma_to_rgb(v3_lin, L_lin, L_wie)),
        ("V3 RL\n(Moffat 18 it)", apply_luma_to_rgb(v3_lin, L_lin, L_rl18)),
        ("V3 Balanced\n(RL16+Wav)", apply_luma_to_rgb(v3_lin, L_lin, L_bal)),
        ("V3 Crisp\n(RL22+Wav+LMC)", apply_luma_to_rgb(v3_lin, L_lin, L_crisp)),
        ("V3 Hero\n(Masked LMC)", v3_hero),
    ]

    # Exact SAME coordinates across all columns: Limb, Crater (Tycho), Flat Mare (Mare Serenitatis interior!)
    # Check flat mare coordinates: upper-left/mid-left dark smooth plain around y=560..720, x=320..480 (let's verify visually & quantitatively!)
    regions = [
        ("Rìa sáng (SE Limb)", (slice(880, 1080), slice(1000, 1200))),
        ("Hố va chạm (Tycho)", (slice(850, 1050), slice(480, 680))),
        ("Biển phẳng (Mare Ser.)", (slice(540, 720), slice(300, 480))),
    ]

    # Quantitative noise / grain in flat mare + overshoot/undershoot on sunlit limb + bright crater!
    def mare_grain_std(img2d, sl):
        p = img2d[sl]
        hp = p - gaussian_filter(p, 2.2)  # removes smooth albedo shading, isolates fine grain + micro-pits
        return float(np.std(hp))

    def limb_overshoot_stats(img2d):
        # Measure along 24 brightest sunlit-limb radial rays (right/bottom sunlit rim)
        m = img2d > 20.0
        ys, xs = np.where(m)
        cy, cx = float(ys.mean()), float(xs.mean())
        r_e = 0.5 * np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min()))
        rs = np.linspace(r_e - 28.0, r_e + 16.0, 220)
        ov_pcts, un_vals, profs = [], [], []
        for ang in np.linspace(-0.7, 1.3, 24):
            xr = cx + rs * np.cos(ang)
            yr = cy + rs * np.sin(ang)
            if xr.max() >= img2d.shape[1] - 2 or yr.max() >= img2d.shape[0] - 2:
                continue
            p = map_coordinates(img2d, [yr, xr], order=3, mode="nearest")
            plateau = float(np.median(p[:45]))  # interior r - 28..r - 20
            if plateau < 50.0:
                continue
            peak = float(np.max(p[45:160]))
            ov_pcts.append(100.0 * (peak - plateau) / plateau)
            un_vals.append(float(np.min(p[140:])))
            profs.append(p / plateau)
        return (
            round(float(np.median(ov_pcts)), 2),
            round(float(np.max(ov_pcts)), 2),
            round(float(np.min(un_vals)), 3),
            rs - r_e,
            np.median(profs, axis=0),
        )

    # Also measure single Tycho-rim 1D horizontal trace across crater edge
    ty_y = 950
    ty_xs = np.arange(535, 625)

    q_table = {}
    fig, axes = plt.subplots(3, len(models), figsize=(20.5, 9.2), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.03, hspace=0.08, left=0.035, right=0.99, top=0.89, bottom=0.02)

    limb_traces = {}
    tycho_traces = {}
    for j, (ttl, arr) in enumerate(models):
        im = disp_matched(arr)
        g = arr[1]
        mg = mare_grain_std(g, regions[2][1])
        ov_med, ov_max, un_min, r_rel, prof_med = limb_overshoot_stats(g)
        limb_traces[ttl.split("\n")[0]] = (r_rel, prof_med)
        tycho_traces[ttl.split("\n")[0]] = g[ty_y, ty_xs] / max(float(np.median(g[ty_y, ty_xs])), 1.0)
        q_table[ttl.replace("\n", " ")] = {
            "mare_hp_std_adu": round(mg, 3),
            "limb_overshoot_med_pct": ov_med,
            "limb_overshoot_max_pct": ov_max,
            "limb_sky_min_adu": un_min,
            "disk_p50_adu": round(float(np.median(g[g > 15.0])), 2),
        }
        for i, (rname, sl) in enumerate(regions):
            axes[i, j].imshow(im[sl])
            if i == 0:
                axes[i, j].set_title(ttl, fontsize=9.2, pad=5)
            if j == 0:
                axes[i, j].set_ylabel(rname, fontsize=9.5, labelpad=4)
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
            else:
                axes[i, j].axis("off")
    fig.suptitle(f"Matched-Stretch Crop Audit (Shared Linear Range: 0..{shared_hi:.1f} ADU, γ={shared_gamma}, Exact Same Coordinates)", fontsize=12.5)
    fig.savefig(os.path.join(AUDIT_DIR, "matched_crops_audit.png"), dpi=145)
    plt.close(fig)

    # Plot 1D Sunlit-Limb Overshoot & Tycho-Rim Edge Profiles
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), facecolor="#FFFFFF")
    pal = {
        "V2 Linear": ("#888888", ":"),
        "V3 Linear": ("#111111", "-"),
        "V3 Wiener": ("#1f77b4", "--"),
        "V3 RL": ("#2ca02c", "-."),
        "V3 Balanced": ("#ff7f0e", "-"),
        "V3 Crisp": ("#d62728", "-"),
        "V3 Hero": ("#9467bd", "--"),
    }
    for k, (rr, pr) in limb_traces.items():
        col, ls = pal[k]
        ax1.plot(rr, pr, color=col, ls=ls, lw=1.4, label=k)
    ax1.axhline(1.0, color="#aaa", ls=":", lw=0.8)
    ax1.set_xlim(-18, 12)
    ax1.set_xlabel("Radius relative to sunlit limb (2× px)")
    ax1.set_ylabel("Normalized intensity (plateau = 1.0)")
    ax1.set_title("Sunlit-Limb 1D Profile (Median of 24 Rays — Check Overshoot!)")
    ax1.legend(frameon=False, fontsize=7.8, loc="lower left")

    for k, tr in tycho_traces.items():
        col, ls = pal[k]
        ax2.plot(ty_xs, tr, color=col, ls=ls, lw=1.4, label=k)
    ax2.set_xlabel("X coordinate at y=950 (2× px)")
    ax2.set_ylabel("Normalized intensity (row median = 1.0)")
    ax2.set_title("Tycho Crater-Rim Cross-Section (Check Sharpness vs Harsh Edge!)")
    ax2.legend(frameon=False, fontsize=7.8, loc="upper left")

    for ax in (ax1, ax2):
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(AUDIT_DIR, "profiles_limb_and_tycho.png"), dpi=150)
    plt.close(fig)

    print("[AUDIT 4] Quantitative mare/limb ringing table:")
    for k, v in q_table.items():
        print(f"  {k:32s}: mare_hp={v['mare_hp_std_adu']:.3f} | limb_ov_med={v['limb_overshoot_med_pct']:+.2f}% (max={v['limb_overshoot_max_pct']:+.2f}%) | sky_min={v['limb_sky_min_adu']:.3f}")
    return q_table


def update_fits_headers():
    files_meta = [
        ("lunar_v3_linear_science.fits", "LINEAR_SCIENCE", "Unsharpened science product; AP48_k350 Malvar-He-Cutler + exact cubic B-spline"),
        ("lunar_v3_hybrid_balanced.fits", "HYBRID_BALANCED_PRESENTATION", "Moffat RL16 + AstroSurface 5-layer wavelets (recommended presentation image)"),
        ("lunar_v3_hero_science.fits", "HERO_CRISP_PRESENTATION", "Moffat RL20 + AstroSurface wavelets + interior-masked mid-tone relief"),
    ]
    with open(os.path.join(V3_DIR, "v3_final_report.json")) as f:
        rep = json.load(f)
    wb = rep["wb_gains"]
    disp = rep["dispersion_correction_2x_px"]
    verified = {}
    for fname, prod_type, note in files_meta:
        p = os.path.join(V3_DIR, fname)
        with fits.open(p, mode="update") as hdul:
            h = hdul[0].header
            h["PRODTYPE"] = (prod_type, "Product role (science vs presentation)")
            h["BUNIT"] = ("ADU_RAW8_BG_SUB_WB", "Linear bg-subtracted RAW8 ADU, neutral-WB scaled")
            h["PLANE1"] = ("R", "Axis3=0: IMX585 Red channel (IRCUT visible)")
            h["PLANE2"] = ("G", "Axis3=1: IMX585 Green channel (IRCUT visible)")
            h["PLANE3"] = ("B", "Axis3=2: IMX585 Blue channel (IRCUT visible)")
            h["CTYPE3"] = ("RGB_BAND", "3 color planes: R, G, B (axis 0 in Python)")
            h["WB_R"] = (float(wb["R"]), "Highland/disk median WB multiplier for R")
            h["WB_G"] = (float(wb["G"]), "Reference WB multiplier for G")
            h["WB_B"] = (float(wb["B"]), "Highland/disk median WB multiplier for B")
            h["DISP_RGX"] = (float(disp["R-G_center_2x"][0]), "Measured R-G x shift removed (2x px)")
            h["DISP_RGY"] = (float(disp["R-G_center_2x"][1]), "Measured R-G y shift removed (2x px)")
            h["DISP_BGX"] = (float(disp["B-G_center_2x"][0]), "Measured B-G x shift removed (2x px)")
            h["DISP_BGY"] = (float(disp["B-G_center_2x"][1]), "Measured B-G y shift removed (2x px)")
            h["PIXUNIT"] = ("arcsec/px", "Physical unit of PIXSCALE")
            h["WCSNOTE"] = ("NOT_PLATE_SOLVED", "Orientation matches ref RAW-002 #6987")
            h["COLORCAL"] = ("RELATIVE_ONLY", "No spectral calib; NOT wt% FeO/TiO2")
            h["DATANOTE"] = (note[:68], "Processing summary")
            hdul.flush()
        with fits.open(p) as hdul:
            h = hdul[0].header
            verified[fname] = {
                "shape": list(hdul[0].data.shape),
                "dtype": str(hdul[0].data.dtype),
                "BUNIT": h["BUNIT"],
                "PLANES": [h["PLANE1"], h["PLANE2"], h["PLANE3"]],
                "COLORCAL": h["COLORCAL"],
                "PIXSCALE": h["PIXSCALE"],
            }
    print("[AUDIT 5] Updated & verified FITS headers:", list(verified.keys()))
    return verified


def main():
    t0 = time.time()
    tbl = load_table(TABLE_CSV)
    with open(V2_REPORT) as f:
        v2r = json.load(f)
    mm = np.memmap(ROI_BIN, dtype=np.uint8, mode="r", shape=(len(tbl["global_idx"]), ROI_SIZE, ROI_SIZE))

    r1 = audit_outliers_100_130s(tbl)
    r2 = validate_rotation_holdout(mm, tbl, v2r)
    r3 = compute_rigorous_frc(mm, tbl, v2r)
    r4 = audit_matched_crops_and_ringing()
    r5 = update_fits_headers()

    audit = {
        "outliers_100_130s": r1,
        "rotation_holdout_validation": r2,
        "rigorous_frc": r3,
        "matched_crops_and_ringing": r4,
        "fits_headers_verified": r5,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(AUDIT_DIR, "v3_audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"\nDONE V3.1 SCIENTIFIC AUDIT in {audit['elapsed_s']}s -> {AUDIT_DIR}")


if __name__ == "__main__":
    main()
