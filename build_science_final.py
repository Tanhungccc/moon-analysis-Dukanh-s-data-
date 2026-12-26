import hashlib
import json
import os
import platform
import time
import numpy as np
import cupy as cp
from cupyx.scipy import ndimage as cp_ndi
import scipy
import astropy
from astropy.io import fits
from scipy.ndimage import gaussian_filter, map_coordinates, binary_fill_holes, binary_erosion, shift as ndi_shift
from skimage.restoration import richardson_lucy
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, r"d:\Radio Telescope\lunar_20261225")
from v3_local_ap_stack import (
    load_table, malvar_g_only_gpu, malvar_demosaic_gpu, make_global_bp,
    align_single_shift, stack_global_malvar_2x, compute_frc, check_fft_spike,
    measure_limb_psf_full, ROI_BIN, TABLE_CSV, V2_REPORT, ROI_SIZE, OUT_SIZE, PLATE_1X, PLATE_2X,
)
from v3_deconv_and_compare import (
    make_moffat_psf, wiener_deconv_2d, RAYLEIGH_ARCSEC, DAWES_ARCSEC,
)

WORK = r"D:\tmp\lunar_stack_20261225"
V3B_DIR = os.path.join(WORK, "stacks_v3b")
AUDIT_JSON = r"d:\Radio Telescope\lunar_20261225\outputs\v3\audit\v3_audit_report.json"
OUT_DIR = r"d:\Radio Telescope\lunar_20261225\outputs\science_final"
os.makedirs(OUT_DIR, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_rotation_models(v2r, audit):
    # Compare pure ephemeris, V2 linear (a*dq + b), and quadratic (a2*dq^2 + a1*dq + b)
    # strictly out-of-sample on the 18 independent holdout frames from v3_audit_report.json!
    rc = v2r["rotation_calibration"]
    ref_idx = 6987
    pts = [
        (float(s["dq_deg"]), float(s["theta_emp_deg"]))
        for s in rc["samples"] if s["peak"] > 0.35 and int(s["gi"]) != ref_idx
    ]
    dq_tr = np.array([p[0] for p in pts])
    th_tr = np.array([p[1] for p in pts])
    # Same robust inlier mask as V2
    c1_0 = np.polyfit(dq_tr, th_tr, 1)
    mad0 = 1.4826 * np.median(np.abs(th_tr - np.polyval(c1_0, dq_tr)))
    inl = np.abs(th_tr - np.polyval(c1_0, dq_tr)) <= max(2.5 * mad0, 0.04)
    dq_tr, th_tr = dq_tr[inl], th_tr[inl]

    c_lin = np.polyfit(dq_tr, th_tr, 1)
    c_quad = np.polyfit(dq_tr, th_tr, 2)

    hold = audit["rotation_holdout_validation"]["samples"]
    dq_h = np.array([float(r["dq_deg"]) for r in hold])
    th_h = np.array([float(r["theta_emp_deg"]) for r in hold])

    rmse_eph = float(np.sqrt(np.mean((th_h - dq_h) ** 2)))
    rmse_lin = float(np.sqrt(np.mean((th_h - np.polyval(c_lin, dq_h)) ** 2)))
    rmse_quad = float(np.sqrt(np.mean((th_h - np.polyval(c_quad, dq_h)) ** 2)))
    max_lin = float(np.max(np.abs(th_h - np.polyval(c_lin, dq_h))))
    max_quad = float(np.max(np.abs(th_h - np.polyval(c_quad, dq_h))))

    # Also test 2-parameter time-linear vs time-quadratic? Actually dq is monotonic in t over 12 min!
    # Adopt quadratic ONLY if holdout RMSE improves by >= 10% (avoids overfitting!)
    use_quad = rmse_quad <= 0.90 * rmse_lin
    chosen_model = "quadratic" if use_quad else "linear"
    chosen_coefs = [float(x) for x in (c_quad if use_quad else c_lin)]
    res = {
        "n_train_inliers": int(len(dq_tr)),
        "n_holdout": int(len(dq_h)),
        "linear_coefs": [round(float(x), 7) for x in c_lin],
        "quad_coefs": [round(float(x), 7) for x in c_quad],
        "holdout_rmse_eph_deg": round(rmse_eph, 5),
        "holdout_rmse_lin_deg": round(rmse_lin, 5),
        "holdout_rmse_quad_deg": round(rmse_quad, 5),
        "holdout_max_lin_deg": round(max_lin, 5),
        "holdout_max_quad_deg": round(max_quad, 5),
        "adoption_rule": "Adopt quadratic only if holdout RMSE improves >= 10% over linear",
        "chosen_model": chosen_model,
        "chosen_coefs": chosen_coefs,
        "chosen_holdout_rmse_deg": round(rmse_quad if use_quad else rmse_lin, 5),
        "chosen_limb_rmse_px_1x": round(float(271.0 * np.radians(rmse_quad if use_quad else rmse_lin)), 3),
    }
    print(f"[ROT] Holdout RMSE: eph={rmse_eph:.5f}° | lin={rmse_lin:.5f}° (max {max_lin:.5f}°) | quad={rmse_quad:.5f}° (max {max_quad:.5f}°) -> chosen={chosen_model}")
    return res


def eval_region_metrics(arr_chw, mare_sl, tycho_sl, limb_sl):
    g = arr_chw[1]
    # Sky corner ring (guaranteed outside disk)
    ys, xs = np.where(g > 20.0)
    cy, cx = float(ys.mean()), float(xs.mean())
    r_e = 0.5 * np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min()))
    yy, xx = np.ogrid[:g.shape[0], :g.shape[1]]
    rr = np.hypot(yy - cy, xx - cx)
    sky_m = (rr > 590) & (rr < 660)
    sky_std = float(np.std(g[sky_m])) if sky_m.sum() > 1000 else float(np.std(g[:120, :120]))
    sky_min = float(np.min(g[sky_m])) if sky_m.sum() > 1000 else float(np.min(g[:120, :120]))

    # Flat mare high-pass grain std (removes gentle albedo slope)
    mp = g[mare_sl]
    mare_hp = float(np.std(mp - gaussian_filter(mp, 2.2)))
    mare_snr = float(np.median(mp) / max(mare_hp, 1e-6))

    # Sunlit limb overshoot vs local interior plateau (24 rays)
    rs = np.linspace(r_e - 28.0, r_e + 16.0, 220)
    ovs, profs = [], []
    for ang in np.linspace(-0.7, 1.3, 24):
        xr = cx + rs * np.cos(ang)
        yr = cy + rs * np.sin(ang)
        if xr.max() >= g.shape[1] - 2 or yr.max() >= g.shape[0] - 2:
            continue
        p = map_coordinates(g, [yr, xr], order=3, mode="nearest")
        plat = float(np.median(p[:45]))
        if plat < 50.0:
            continue
        ovs.append(100.0 * (float(np.max(p[45:160])) - plat) / plat)
        profs.append(p / plat)

    # Flux conservation inside disk core
    disk_m = g > 15.0
    disk_flux = float(np.sum(g[disk_m]))
    psf = measure_limb_psf_full(g, PLATE_2X)
    return {
        "esf_10_90_arcsec": psf["esf_10_90_fwhm_arcsec"],
        "moffat_fwhm_arcsec": psf["moffat_fwhm_arcsec"],
        "gauss_fwhm_arcsec": psf["gauss_fwhm_arcsec"],
        "sky_ring_std_adu": round(sky_std, 4),
        "sky_ring_min_adu": round(sky_min, 4),
        "mare_hp_std_adu": round(mare_hp, 3),
        "mare_signal_to_hp": round(mare_snr, 2),
        "limb_overshoot_med_pct": round(float(np.median(ovs)), 2),
        "limb_overshoot_max_pct": round(float(np.max(ovs)), 2),
        "disk_flux_sum": disk_flux,
        "neg_pixel_frac_disk": round(float(np.mean(arr_chw[:, disk_m] < -1e-4)), 6),
    }, (rs - r_e, np.median(profs, axis=0))


def apply_sky_bg_and_dispersion(rgb, disp_rg, disp_bg):
    # Pure separate-channel sub-pixel dispersion alignment (recorded in header!)
    out = rgb.copy().astype(np.float32)
    out[0] = ndi_shift(rgb[0], (-disp_rg[1], -disp_rg[0]), order=3, mode="constant", cval=0.0)
    out[2] = ndi_shift(rgb[2], (-disp_bg[1], -disp_bg[0]), order=3, mode="constant", cval=0.0)
    # Subtract sky pedestal estimated from outer annulus r in [590, 660] px
    g = out[1]
    ys, xs = np.where(g > 20.0)
    cy, cx = float(ys.mean()), float(xs.mean())
    yy, xx = np.ogrid[:OUT_SIZE, :OUT_SIZE]
    rr = np.hypot(yy - cy, xx - cx)
    ring = (rr > 590) & (rr < 660) & (np.abs(g) > 1e-6)
    bg_sub = {}
    for ch, nm in [(0, "R"), (1, "G"), (2, "B")]:
        b = float(np.median(out[ch][ring])) if ring.sum() > 500 else 0.0
        out[ch] = out[ch] - b
        bg_sub[nm] = round(b, 5)
    # Note: do NOT aggressively clip negative sky noise around 0 in scientific raw linear FITS!
    return out, bg_sub


def apply_conservative_restoration(img_chw, mode):
    # Apply identical restoration per channel (preserves exact R/G/B linearity ratios, zero cross-channel mixing!)
    out = np.empty_like(img_chw)
    if mode == "P0_linear":
        return img_chw.copy()
    psf = make_moffat_psf(fwhm_px=2.20, beta=2.5, size=21)
    if mode == "P1_rl4_mild":
        for c in range(3):
            vmax = max(float(np.percentile(img_chw[c][img_chw[c] > 5.0], 99.95)) * 1.15, 1.0)
            ch = np.clip(img_chw[c] / vmax, 0.0, 1.0)
            out[c] = richardson_lucy(ch, psf, num_iter=4, clip=False).astype(np.float32) * vmax
        return out
    if mode == "P2_rl8_mod":
        for c in range(3):
            vmax = max(float(np.percentile(img_chw[c][img_chw[c] > 5.0], 99.95)) * 1.15, 1.0)
            ch = np.clip(img_chw[c] / vmax, 0.0, 1.0)
            out[c] = richardson_lucy(ch, psf, num_iter=8, clip=False).astype(np.float32) * vmax
        return out
    if mode == "P3_wiener_reg":
        # Strongly regularized Wiener (high K=0.025 avoids noise amplification & ringing)
        for c in range(3):
            out[c] = wiener_deconv_2d(np.maximum(img_chw[c], 0.0), make_moffat_psf(2.30, 2.5, 25), k_reg=0.025)
        return out
    raise ValueError(mode)


def main():
    t0 = time.time()
    tbl = load_table(TABLE_CSV)
    with open(V2_REPORT) as f:
        v2r = json.load(f)
    with open(AUDIT_JSON) as f:
        audit = json.load(f)
    with open(os.path.join(V3B_DIR, "v3b_report.json")) as f:
        v3br = json.load(f)

    # 1. Test linear vs quadratic rotation strictly out-of-sample on the 18 independent holdout frames
    rot_res = test_rotation_models(v2r, audit)

    # 2. Align RAW-002 good-transparency frames with chosen validated rotation model & Malvar G
    n_tot = len(tbl["global_idx"])
    mm = np.memmap(ROI_BIN, dtype=np.uint8, mode="r", shape=(n_tot, ROI_SIZE, ROI_SIZE))
    v2_good = np.where((tbl["video_id"] == 2) & (tbl["good_trans"] > 0.5))[0]
    ref_idx = int(v2_good[np.argmax(tbl["q_score"][v2_good])])
    q_ref = float(tbl["q_deg"][ref_idx])

    # Extra explicit outlier gate (lesson learned from RAW-001 124-126 s jump check!)
    med_cy2 = float(np.median(tbl["cy"][v2_good]))
    med_cx2 = float(np.median(tbl["cx"][v2_good]))
    v2_geom_ok = v2_good[(np.abs(tbl["cy"][v2_good] - med_cy2) < 40.0) & (np.abs(tbl["cx"][v2_good] - med_cx2) < 40.0)]

    win_g, bp_g = make_global_bp(ROI_SIZE)
    ref_g = malvar_g_only_gpu(mm[ref_idx], tbl["bg_g1"][ref_idx], tbl["bg_r"][ref_idx], tbl["bg_b"][ref_idx], tbl["bg_g2"][ref_idx])
    ref_fc = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win_g) * bp_g)

    shifts = np.zeros((n_tot, 2), dtype=np.float32)
    rots = np.zeros(n_tot, dtype=np.float32)
    peaks = np.zeros(n_tot, dtype=np.float32)
    coefs = rot_res["chosen_coefs"]
    for gi in v2_geom_ok:
        dq = float(tbl["q_deg"][gi] - q_ref)
        ang = float(np.polyval(coefs, dq))
        rots[gi] = ang
        g = malvar_g_only_gpu(mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi])
        gr = cp_ndi.rotate(g, ang, reshape=False, order=1, mode="constant", cval=0.0) if abs(ang) > 1e-4 else g
        dx, dy, pk = align_single_shift(ref_fc, gr, win_g, bp_g)
        shifts[gi] = [dx, dy]
        peaks[gi] = pk
    v2_ok = v2_geom_ok[(peaks[v2_geom_ok] > 0.08) & (np.abs(shifts[v2_geom_ok, 0]) < 50.0) & (np.abs(shifts[v2_geom_ok, 1]) < 50.0)]
    v2_by_q = v2_ok[np.argsort(tbl["q_score"][v2_ok])[::-1]]
    print(f"[STACK] RAW-002 aligned QC pass: {len(v2_ok)}/{len(v2_good)} (geom gate removed {len(v2_good)-len(v2_geom_ok)})")

    # 3. Compare linear stacking options on INDEPENDENT early-vs-late halves + full-stack metrics:
    #    - g_t15 (global Malvar + B-spline, top 15%, N=1037)
    #    - g_t25 (global Malvar + B-spline, top 25%, N=1729 — higher SNR!)
    #    - g_t10 (global Malvar + B-spline, top 10%, N=691 — sharper seeing subset!)
    #    - ap48_k350 (from existing v3b output, checked alongside for full comparability!)
    disp_rg = tuple(v3br["dispersion_pure_bayer"]["R-G_center_2x"])
    disp_bg = tuple(v3br["dispersion_pure_bayer"]["B-G_center_2x"])

    limb_sl = (slice(880, 1080), slice(1000, 1200))
    tycho_sl = (slice(850, 1050), slice(480, 680))
    mare_sl = (slice(540, 720), slice(300, 480))
    c_mid, hw = 704, 520
    frc_sl = (slice(c_mid - hw, c_mid + hw), slice(c_mid - hw, c_mid + hw))

    stack_evals = {}
    full_stacks = {}
    half_stacks = {}

    for label, frac in [("lin_g_t10", 0.10), ("lin_g_t15", 0.15), ("lin_g_t25", 0.25)]:
        idxs = v2_by_q[:int(frac * len(v2_by_q))]
        ws = (np.clip(tbl["q_score"][idxs], 0.05, 1.0) ** 2).astype(np.float32)
        arr_raw = cp.asnumpy(stack_global_malvar_2x(mm, tbl, idxs, shifts, rots, ws))
        arr_clean, bg_sub = apply_sky_bg_and_dispersion(arr_raw, disp_rg, disp_bg)
        full_stacks[label] = (arr_clean, bg_sub, idxs)

        # Chronologically independent split: early half vs late half!
        t_sel = tbl["t_rel_s"][idxs]
        m_e = t_sel <= float(np.median(t_sel))
        m_l = ~m_e
        ha_raw = cp.asnumpy(stack_global_malvar_2x(mm, tbl, idxs[m_e], shifts, rots, ws[m_e]))
        hb_raw = cp.asnumpy(stack_global_malvar_2x(mm, tbl, idxs[m_l], shifts, rots, ws[m_l]))
        ha, _ = apply_sky_bg_and_dispersion(ha_raw, disp_rg, disp_bg)
        hb, _ = apply_sky_bg_and_dispersion(hb_raw, disp_rg, disp_bg)
        half_stacks[label] = (ha, hb)

        # Compute empirical reproducibility SNR = std(avg) / std((A-B)/2) on Mare + Full disk!
        diff_g = 0.5 * (ha[1] - hb[1])
        avg_g = 0.5 * (ha[1] + hb[1])
        # Exclude extreme 0-edge corners
        snr_disk = float(avg_g[450:950, 450:950].std() / max(diff_g[450:950, 450:950].std(), 1e-6))
        sky_diff_std = float(np.std(diff_g[20:160, 20:160]))
        mare_diff_std = float(np.std(diff_g[mare_sl]))
        mare_rep_snr = float(np.median(avg_g[mare_sl]) / max(mare_diff_std, 1e-6))

        freqs, frc_el, c143_el, c05_el = compute_frc(ha[1][frc_sl], hb[1][frc_sl])
        mt, _ = eval_region_metrics(arr_clean, mare_sl, tycho_sl, limb_sl)
        fft_c = check_fft_spike(arr_clean[1])
        stack_evals[label] = {
            "n_frames": int(len(idxs)),
            "n_early_late": [int(m_e.sum()), int(m_l.sum())],
            "bg_sub_adu": bg_sub,
            "fft_05_05_disk": fft_c["disk_05_05_ratio"],
            "repro_disk_snr": round(snr_disk, 1),
            "repro_mare_noise_adu": round(mare_diff_std, 4),
            "repro_mare_snr": round(mare_rep_snr, 1),
            "repro_sky_noise_adu": round(sky_diff_std, 4),
            "frc_el_cut05_nyq": round(c05_el, 4),
            "frc_el_cut0143_nyq": round(c143_el, 4),
            "frc_el_res05_arcsec": round(2.0 * PLATE_2X / max(c05_el, 1e-3), 3),
            "frc_el_res0143_arcsec": round(2.0 * PLATE_2X / max(c143_el, 1e-3), 3),
            "metrics": mt,
        }
        print(f"  [{label}] N={len(idxs):4d} | repro_SNR(disk/mare)={snr_disk:.1f}x/{mare_rep_snr:.1f}x | mare_noise={mare_diff_std:.4f} | FRC_el(0.5/0.143)={c05_el:.3f}/{c143_el:.3f} | ESF={mt['esf_10_90_arcsec']:.2f}\"")

    # Also evaluate existing V3b ap48_k350 (for completeness, note: no clean independent half stored without shared ref)
    ap48_raw = fits.getdata(os.path.join(V3B_DIR, "ap48_k350_2x.fits")).astype(np.float32)
    ap48_clean, ap48_bg = apply_sky_bg_and_dispersion(ap48_raw, disp_rg, disp_bg)
    ap48_mt, _ = eval_region_metrics(ap48_clean, mare_sl, tycho_sl, limb_sl)
    stack_evals["lin_ap48_k350_v3b"] = {
        "n_frames": "350/AP across 2666 touched",
        "bg_sub_adu": ap48_bg,
        "fft_05_05_disk": check_fft_spike(ap48_clean[1])["disk_05_05_ratio"],
        "metrics": ap48_mt,
        "note": "No separate independent half-stack FRC without shared reference; listed for metric cross-check only",
    }
    print(f"  [lin_ap48_k350_v3b] ESF={ap48_mt['esf_10_90_arcsec']:.2f}\" Moff={ap48_mt['moffat_fwhm_arcsec']:.2f}\" mare_hp={ap48_mt['mare_hp_std_adu']:.3f} (ref-only)")

    # Select winning reproducible linear science stack among global independently-verified stacks:
    # Balance high reproducibility SNR + strong independent early-vs-late FRC + clean geometry (g_t15 vs g_t25 vs g_t10)
    # Pre-registered tie-breaker: highest early-vs-late FRC(0.5) subject to repro_mare_snr >= 150!
    cands_lin = ["lin_g_t10", "lin_g_t15", "lin_g_t25"]
    elig = [k for k in cands_lin if stack_evals[k]["repro_mare_snr"] >= 150.0] or cands_lin
    best_lin_name = max(elig, key=lambda k: (stack_evals[k]["frc_el_cut05_nyq"], stack_evals[k]["repro_mare_snr"]))
    best_lin, best_bg, best_idxs = full_stacks[best_lin_name]
    ha_best, hb_best = half_stacks[best_lin_name]
    print(f"\n[SELECT LINEAR] Winner: {best_lin_name} (eligible={elig}, repro_mare_snr={stack_evals[best_lin_name]['repro_mare_snr']:.1f}x, FRC_el_0.5={stack_evals[best_lin_name]['frc_el_cut05_nyq']:.4f})")

    # 4. Test conservative restoration options P0..P3 against STRICT PRE-REGISTERED FIDELITY GATES!
    #    Gates for adopting any deconvolution over P0_linear:
    #      (a) Flux conservation error <= 0.5%
    #      (b) Early-vs-late FRC(0.5) NOT degraded (delta >= -0.005)
    #      (c) Median sunlit-limb overshoot <= +10.0%
    #      (d) Mare reproducibility noise (|A-B|/2) increase <= 1.35x vs linear
    #      (e) Zero negative sky ringing worse than linear - 0.5 ADU
    p0_mt, _ = eval_region_metrics(best_lin, mare_sl, tycho_sl, limb_sl)
    p0_flux = p0_mt["disk_flux_sum"]
    p0_diff_mare = float(np.std(0.5 * (ha_best[1] - hb_best[1])[mare_sl]))
    p0_frc05 = stack_evals[best_lin_name]["frc_el_cut05_nyq"]

    rest_evals = {}
    rest_imgs = {}
    limb_profiles = {}
    tycho_profiles = {}
    ty_y = 950
    ty_xs = np.arange(535, 625)

    for mode in ["P0_linear", "P1_rl4_mild", "P2_rl8_mod", "P3_wiener_reg"]:
        rm = apply_conservative_restoration(best_lin, mode)
        rm_a = apply_conservative_restoration(ha_best, mode)
        rm_b = apply_conservative_restoration(hb_best, mode)
        rest_imgs[mode] = rm

        mt, (r_rel, lp) = eval_region_metrics(rm, mare_sl, tycho_sl, limb_sl)
        limb_profiles[mode] = (r_rel, lp)
        tycho_profiles[mode] = rm[1, ty_y, ty_xs] / max(float(np.median(rm[1, ty_y, ty_xs])), 1.0)

        diff_m = float(np.std(0.5 * (rm_a[1] - rm_b[1])[mare_sl]))
        _, frc_rm, f143_rm, f05_rm = compute_frc(rm_a[1][frc_sl], rm_b[1][frc_sl])
        flux_err_pct = 100.0 * (mt["disk_flux_sum"] - p0_flux) / p0_flux
        noise_mult = diff_m / max(p0_diff_mare, 1e-6)
        gates = {
            "flux_ok": abs(flux_err_pct) <= 0.5,
            "frc_ok": (f05_rm - p0_frc05) >= -0.005,
            "overshoot_ok": mt["limb_overshoot_med_pct"] <= 10.0,
            "noise_ok": noise_mult <= 1.35,
            "sky_ring_ok": mt["sky_ring_min_adu"] >= (p0_mt["sky_ring_min_adu"] - 0.5),
        }
        all_pass = all(gates.values())
        rest_evals[mode] = {
            "metrics": mt,
            "flux_err_pct": round(flux_err_pct, 4),
            "repro_mare_noise_adu": round(diff_m, 4),
            "noise_multiplier_vs_linear": round(noise_mult, 3),
            "frc_el_cut05_nyq": round(f05_rm, 4),
            "frc_el_cut0143_nyq": round(f143_rm, 4),
            "gates": gates,
            "all_gates_pass": all_pass,
        }
        print(f"  [{mode:14s}] flux_err={flux_err_pct:+.3f}% | noise_x={noise_mult:.2f}x | limb_ov={mt['limb_overshoot_med_pct']:+.2f}% | sky_min={mt['sky_ring_min_adu']:+.3f} | FRC_el(0.5/0.143)={f05_rm:.3f}/{f143_rm:.3f} | PASS={all_pass}")

    # Pre-registered decision: only deviate from P0_linear if a conservative restoration passes ALL gates!
    # Otherwise keep P0_linear strictly as the final science product!
    passing_nonlin = [m for m in ["P1_rl4_mild", "P2_rl8_mod", "P3_wiener_reg"] if rest_evals[m]["all_gates_pass"]]
    if passing_nonlin:
        final_mode = max(passing_nonlin, key=lambda m: (rest_evals[m]["frc_el_cut0143_nyq"], -rest_evals[m]["metrics"]["moffat_fwhm_arcsec"]))
    else:
        final_mode = "P0_linear"
    print(f"\n[FINAL SCIENCE CHOICE] {final_mode} (passing non-linear candidates: {passing_nonlin})")

    # 5. Compute neutral sunlit-disk white balance multipliers (stored in header for EXACT reversibility; PrimaryHDU stays raw ADU!)
    g_sc = best_lin[1]
    ys_d, xs_d = np.where(g_sc > 20.0)
    cy_d, cx_d = float(ys_d.mean()), float(xs_d.mean())
    yy, xx = np.ogrid[:OUT_SIZE, :OUT_SIZE]
    rr_d = np.hypot(yy - cy_d, xx - cx_d)
    disk_core = binary_erosion(binary_fill_holes(g_sc > 14.0), iterations=5)
    sky_ring = (rr_d > 590) & (rr_d < 660)
    sunlit = (g_sc > max(10.0, float(np.percentile(g_sc[disk_core], 45)))) & disk_core
    med_g = float(np.median(g_sc[sunlit]))
    wb_gains = {
        "R": round(med_g / max(float(np.median(best_lin[0][sunlit])), 1e-6), 6),
        "G": 1.0,
        "B": round(med_g / max(float(np.median(best_lin[2][sunlit])), 1e-6), 6),
    }

    # Empirical 1-sigma per-pixel reproducibility uncertainty map (|halfA - halfB| / 2, mildly smoothed for stable error map)
    err_map = np.abs(ha_best - hb_best) * 0.5
    # Also compute pixel-wise mask: 1=disk_core, 2=sunlit_wb_region, 4=sky_bg_ring
    mask_u8 = np.zeros((OUT_SIZE, OUT_SIZE), dtype=np.uint8)
    mask_u8[disk_core] |= 1
    mask_u8[sunlit] |= 2
    mask_u8[sky_ring] |= 4

    # 6. Write reproducible Multi-Extension Science FITS (MEF): Primary=SCI (raw linear ADU), Ext1=ERR, Ext2=MASK!
    final_arr = rest_imgs[final_mode].astype(np.float32)
    hdu0 = fits.PrimaryHDU(final_arr)
    h = hdu0.header
    h["EXTNAME"] = ("SCI", "Science image cube (raw linear bg-subtracted)")
    h["TELESCOP"] = ("ZWO Seestar S30 Pro", "D=30mm, FL=160mm, f/5.33 APO, IRCUT")
    h["INSTRUME"] = ("IMX585_GRBG", "2.9um pixel, 1080x1920 RAW8 crop")
    h["OBJECT"] = ("Moon", "95.9% waxing gibbous, near perigee ~353700 km")
    h["DATE-OBS"] = ("2026-12-25T15:34:06.71Z", "Start of RAW-002 UTC")
    h["PRODTYPE"] = (f"SCIENCE_{final_mode.upper()}", "Selected by pre-registered fidelity gates")
    h["STACKSRC"] = (best_lin_name, "Global Malvar-He-Cutler + exact cubic B-spline")
    h["NFRAMES"] = (int(len(best_idxs)), "Number of RAW-002 frames stacked")
    h["REFFRAME"] = (ref_idx, "global_idx of ref frame (RAW-002 #6987)")
    h["DEMOSAIC"] = ("Malvar-He-Cutler-2004", "5x5 linear GRBG, kills 0.707 Nyq moire")
    h["RESAMPLE"] = ("Cubic-BSpline-ord3-2x", "Exact inverse center-matched warp")
    h["ROTMODEL"] = (rot_res["chosen_model"], "Validated on 18 independent holdout frames")
    h["ROTRMSE"] = (rot_res["chosen_holdout_rmse_deg"], "Holdout rotation RMSE (deg)")
    h["ROT_C0"] = (round(rot_res["chosen_coefs"][0], 7), "Highest-order poly coef in dq")
    h["ROT_C1"] = (round(rot_res["chosen_coefs"][1], 7), "Next poly coef in dq")
    if len(rot_res["chosen_coefs"]) == 3:
        h["ROT_C2"] = (round(rot_res["chosen_coefs"][2], 7), "Constant term (deg)")
    h["PLANE1"] = ("R", "Axis0=0: IMX585 Red (IRCUT visible)")
    h["PLANE2"] = ("G", "Axis0=1: IMX585 Green (IRCUT visible)")
    h["PLANE3"] = ("B", "Axis0=2: IMX585 Blue (IRCUT visible)")
    h["CTYPE3"] = ("RGB_BAND", "3 color planes: R, G, B")
    h["BUNIT"] = ("ADU_RAW8_BG_SUB", "Linear RAW8 ADU, per-Bayer bg subtracted, NO WB")
    h["BG_SUB_R"] = (best_bg["R"], "Residual outer-ring sky subtracted R (ADU)")
    h["BG_SUB_G"] = (best_bg["G"], "Residual outer-ring sky subtracted G (ADU)")
    h["BG_SUB_B"] = (best_bg["B"], "Residual outer-ring sky subtracted B (ADU)")
    h["WB_R"] = (wb_gains["R"], "Optional neutral-disk WB factor for R (not applied)")
    h["WB_G"] = (wb_gains["G"], "Optional neutral-disk WB factor for G (not applied)")
    h["WB_B"] = (wb_gains["B"], "Optional neutral-disk WB factor for B (not applied)")
    h["DISP_RGX"] = (round(float(disp_rg[0]), 4), "R-G shift removed (2x px, pure Bayer NCC)")
    h["DISP_RGY"] = (round(float(disp_rg[1]), 4), "R-G shift removed (2x px, pure Bayer NCC)")
    h["DISP_BGX"] = (round(float(disp_bg[0]), 4), "B-G shift removed (2x px, pure Bayer NCC)")
    h["DISP_BGY"] = (round(float(disp_bg[1]), 4), "B-G shift removed (2x px, pure Bayer NCC)")
    h["PIXSCALE"] = (round(PLATE_2X, 5), "2x supersampled plate scale (arcsec/px)")
    h["PIXUNIT"] = ("arcsec/px", "Physical unit of PIXSCALE")
    h["WCSNOTE"] = ("NOT_PLATE_SOLVED", "Orientation matches RAW-002 #6987")
    h["COLORCAL"] = ("RELATIVE_ONLY", "No spectral calib; NOT wt% FeO/TiO2")
    h["ERRUNIT"] = ("ADU_RAW8_BG_SUB", "EXT1=ERR empirical 1-sigma from |halfA-halfB|/2")
    h["FRC05_EL"] = (stack_evals[best_lin_name]["frc_el_cut05_nyq"], "Early-vs-late FRC=0.5 cutoff (Nyq)")
    h["FRC14_EL"] = (stack_evals[best_lin_name]["frc_el_cut0143_nyq"], "Early-vs-late FRC=0.143 cutoff (Nyq)")
    h["RAYLEIGH"] = (round(RAYLEIGH_ARCSEC, 3), "30mm 550nm Rayleigh limit (arcsec)")

    hdu1 = fits.ImageHDU(err_map.astype(np.float32), name="ERR")
    hdu1.header["BUNIT"] = ("ADU_RAW8_BG_SUB", "Empirical 1-sigma = |early_half - late_half|/2")
    hdu1.header["NOTE"] = ("Includes residual rotation drift + seeing + shot noise", "Conservative uncertainty")

    hdu2 = fits.ImageHDU(mask_u8, name="MASK")
    hdu2.header["BIT1"] = "disk_core (filled g>14 eroded 5px)"
    hdu2.header["BIT2"] = "sunlit_wb_region (used for WB_R/G/B)"
    hdu2.header["BIT4"] = "sky_bg_ring (r=590..660 px)"

    fits_path = os.path.join(OUT_DIR, "lunar_science_best_2x.fits")
    fits.HDUList([hdu0, hdu1, hdu2]).writeto(fits_path, overwrite=True)

    # Save exact list of frame indices used for 100% reproducibility!
    idx_path = os.path.join(OUT_DIR, "frames_used_raw002.csv")
    with open(idx_path, "w", encoding="utf-8") as f:
        f.write("global_idx,frame_idx,t_rel_s,q_score,dx_px_1x,dy_px_1x,rot_deg\n")
        for gi in np.sort(best_idxs):
            f.write(f"{int(gi)},{int(tbl['frame_idx'][gi])},{tbl['t_rel_s'][gi]:.6f},{tbl['q_score'][gi]:.6f},{shifts[gi,0]:.5f},{shifts[gi,1]:.5f},{rots[gi]:.6f}\n")

    # 7. Save clean matched-stretch previews & comparison figures!
    wb_arr = final_arr.copy()
    wb_arr[0] *= wb_gains["R"]
    wb_arr[2] *= wb_gains["B"]
    shared_hi = float(np.percentile(wb_arr[1][sunlit], 99.90))
    gamma = 1.15

    def to_disp_m(arr):
        im = arr.copy()
        im[0] *= wb_gains["R"]
        im[2] *= wb_gains["B"]
        im = np.transpose(im, (1, 2, 0))
        return np.clip(im / shared_hi, 0.0, 1.0) ** (1.0 / gamma)

    # Standalone neutral-WB linear preview PNG (full 1408x1408)
    Image.fromarray((to_disp_m(final_arr) * 255.0 + 0.5).astype(np.uint8)).save(
        os.path.join(OUT_DIR, "lunar_science_best_wb_preview_2x.png")
    )

    # Matched-stretch comparison panel: P0_linear | P1_rl4_mild | P2_rl8_mod | P3_wiener_reg
    # Across exact same 3 regions: SE Limb | Tycho | Mare Serenitatis
    m_keys = ["P0_linear", "P1_rl4_mild", "P2_rl8_mod", "P3_wiener_reg"]
    m_labels = [
        f"P0: Pure Linear ({best_lin_name})\n[PASS=True | ref]",
        f"P1: RL Moffat 4 it\n[PASS={rest_evals['P1_rl4_mild']['all_gates_pass']}]",
        f"P2: RL Moffat 8 it\n[PASS={rest_evals['P2_rl8_mod']['all_gates_pass']}]",
        f"P3: Wiener (K=0.025)\n[PASS={rest_evals['P3_wiener_reg']['all_gates_pass']}]",
    ]
    regs = [("SE Limb", limb_sl), ("Tycho", tycho_sl), ("Mare Ser.", mare_sl)]
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 10.6), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.04, hspace=0.08, left=0.045, right=0.985, top=0.90, bottom=0.02)
    for j, (mk, lbl) in enumerate(zip(m_keys, m_labels)):
        im = to_disp_m(rest_imgs[mk])
        for i, (rnm, sl) in enumerate(regs):
            axes[i, j].imshow(im[sl])
            if i == 0:
                axes[i, j].set_title(lbl, fontsize=9.8, pad=5)
            if j == 0:
                axes[i, j].set_ylabel(rnm, fontsize=10, labelpad=4)
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
            else:
                axes[i, j].axis("off")
    fig.suptitle(f"Conservative Science Restoration Test (Shared Linear Stretch 0..{shared_hi:.1f} ADU, γ={gamma})", fontsize=12.5)
    fig.savefig(os.path.join(OUT_DIR, "science_comparison_matched.png"), dpi=150)
    plt.close(fig)

    # 1D Limb & Tycho profile figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), facecolor="#FFFFFF")
    pcols = {"P0_linear": ("#111", "-"), "P1_rl4_mild": ("#1f77b4", "--"), "P2_rl8_mod": ("#2ca02c", "-."), "P3_wiener_reg": ("#ff7f0e", ":")}
    for mk in m_keys:
        col, ls = pcols[mk]
        rr, pr = limb_profiles[mk]
        ax1.plot(rr, pr, color=col, ls=ls, lw=1.5, label=mk)
        ax2.plot(ty_xs, tycho_profiles[mk], color=col, ls=ls, lw=1.5, label=mk)
    ax1.axhline(1.0, color="#aaa", ls=":", lw=0.8)
    ax1.set_xlim(-18, 12)
    ax1.set_xlabel("Radius rel. to sunlit limb (2× px)")
    ax1.set_ylabel("Normalized intensity (plateau = 1.0)")
    ax1.set_title("Sunlit-Limb 1D Profile (Median of 24 Rays)")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax2.set_xlabel("X coordinate at y=950 (2× px)")
    ax2.set_ylabel("Normalized intensity (row median = 1.0)")
    ax2.set_title("Tycho Crater Cross-Section (y=950)")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "science_profiles_limb_tycho.png"), dpi=150)
    plt.close(fig)

    # Save empirical uncertainty map preview (log/percentile scaled)
    fig, ax = plt.subplots(figsize=(6.8, 5.8), facecolor="#FFFFFF")
    em_g = err_map[1]
    im_e = ax.imshow(em_g, cmap="viridis", vmin=0.0, vmax=float(np.percentile(em_g[disk_core], 99)))
    ax.set_title("Empirical 1σ Uncertainty Map (Green: |early − late| / 2, ADU)")
    ax.axis("off")
    cb = fig.colorbar(im_e, ax=ax, fraction=0.042, pad=0.03)
    cb.set_label("1σ Reproducibility Error (ADU_RAW8_BG_SUB)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "science_uncertainty_err_map.png"), dpi=150)
    plt.close(fig)

    manifest = {
        "final_product": fits_path,
        "final_mode": final_mode,
        "selected_linear_stack": best_lin_name,
        "rotation_model_selection": rot_res,
        "linear_stack_ablation": stack_evals,
        "conservative_restoration_tests": rest_evals,
        "wb_gains_reference_only": wb_gains,
        "dispersion_shift_2x_px_applied": {"R-G": list(disp_rg), "B-G": list(disp_bg)},
        "sky_bg_subtracted_adu": best_bg,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cupy": cp.__version__,
            "astropy": astropy.__version__,
        },
        "source_checksums_sha256": {
            "frame_table_csv": sha256_file(TABLE_CSV),
            "v2_report_json": sha256_file(V2_REPORT),
            "frames_used_csv": sha256_file(idx_path),
            "final_fits": sha256_file(fits_path),
        },
        "limitations": [
            "No photometric absolute flux calibration (counts are linear RAW8 ADU after bg subtraction).",
            "No spectral calibration (IRCUT broad RGB lacks 750/950 nm; B/R is qualitative relative contrast only, NOT wt% FeO/TiO2).",
            "No astrometric WCS plate solve; orientation matches reference frame RAW-002 #6987.",
            "Residual Alt-Az rotation drift (holdout RMSE ~0.03 deg, max ~0.08 deg) and seeing/libration change across the 10-min RAW-002 span limit early-vs-late cross-epoch correlation.",
            "Optical diffraction limits (30 mm aperture): Rayleigh 4.61 arcsec (550 nm), Dawes 3.87 arcsec, incoherent OTF cutoff 3.78 arcsec/cyc (550 nm).",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "science_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDONE SCIENCE FINAL PACKAGE in {manifest['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
