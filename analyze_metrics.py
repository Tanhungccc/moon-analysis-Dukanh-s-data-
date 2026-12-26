import json
import os
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, get_body
from astropy.time import Time
import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORK = r"D:\tmp\lunar_stack_20261225"
METRICS_CSV = os.path.join(WORK, "analysis", "frame_metrics.csv")
OUT_DIR = os.path.join(WORK, "analysis")
SITE_LAT = 10.8817
SITE_LON = 106.8110
T0_UTC = "2026-12-25T15:31:44.268240"
PLATE_SCALE_ARCSEC = 206265.0 * 2.9e-3 / 160.0  # 3.73855 arcsec/px
APERTURE_M = 0.030
LAMBDA_M = 550e-9


def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    data = {}
    arr = np.array(rows, dtype=np.float64)
    for i, k in enumerate(header):
        data[k] = arr[:, i]
    return data


def compute_ephemeris(t_rel_s):
    loc = EarthLocation(lat=SITE_LAT * u.deg, lon=SITE_LON * u.deg, height=20 * u.m)
    # Sample every 5 seconds and interpolate for speed & exact smoothness
    t_grid = np.linspace(float(t_rel_s.min()) - 1.0, float(t_rel_s.max()) + 1.0, 200)
    times = Time(T0_UTC, scale="utc") + t_grid * u.s
    aa = AltAz(obstime=times, location=loc)
    moon = get_body("moon", times, location=loc)
    sun = get_body("sun", times, location=loc)
    maa = moon.transform_to(aa)
    lst = times.sidereal_time("apparent", longitude=loc.lon)
    ha = (lst - moon.ra).rad
    dec = moon.dec.rad
    lat = loc.lat.rad
    q_deg = np.degrees(np.arctan2(np.sin(ha), np.tan(lat) * np.cos(dec) - np.sin(dec) * np.cos(ha)))
    q_unw = np.degrees(np.unwrap(np.radians(q_deg)))
    elong_deg = moon.separation(sun).deg
    dist_km = moon.distance.to(u.km).value
    ang_diam_arcsec = 2.0 * np.degrees(np.arcsin(1737.4 / dist_km)) * 3600.0
    return {
        "q_deg": np.interp(t_rel_s, t_grid, q_unw),
        "alt_deg": np.interp(t_rel_s, t_grid, maa.alt.deg),
        "az_deg": np.interp(t_rel_s, t_grid, maa.az.deg),
        "elong_deg": np.interp(t_rel_s, t_grid, elong_deg),
        "dist_km": np.interp(t_rel_s, t_grid, dist_km),
        "ang_diam_arcsec": np.interp(t_rel_s, t_grid, ang_diam_arcsec),
        "illum": 0.5 * (1.0 - np.cos(np.radians(np.interp(t_rel_s, t_grid, elong_deg)))),
    }


def rank_norm(x):
    order = np.argsort(x)
    r = np.empty_like(x, dtype=np.float64)
    r[order] = np.linspace(0.0, 1.0, len(x))
    return r


def estimate_seeing_from_limb(d, mask):
    # Differential opposite-limb diameter fluctuations suppress global tracking shake.
    # Only use azimuth pairs where both sides have crisp sunlit limb gradients.
    pairs = []
    for a in range(4):
        g_a = d[f"limb_grad{a}"][mask]
        g_b = d[f"limb_grad{a+4}"][mask]
        med_a, med_b = float(np.median(g_a)), float(np.median(g_b))
        if med_a > 12.0 and med_b > 12.0:
            diam_px = d[f"limb_pos{a}"][mask] + d[f"limb_pos{a+4}"][mask]
            # Remove slow linear trend (distance/refraction/focus drift)
            t = d["t_rel_s"][mask]
            coef = np.polyfit(t, diam_px, 1)
            resid_arcsec = (diam_px - np.polyval(coef, t)) * PLATE_SCALE_ARCSEC
            # Robust MAD sigma
            sig = 1.4826 * float(np.median(np.abs(resid_arcsec - np.median(resid_arcsec))))
            # Also report raw std for transparency
            std_raw = float(np.std(resid_arcsec))
            # Uncorrelated opposite-limb angle-of-arrival approximation (theta_moon >> theta_0):
            # var(d_diam) = 2 * var(theta_limb), var(theta_limb) ~ 0.358*(lam/D)^(1/3)*(lam/r0)^(5/3) [rad^2]
            sig_rad = np.radians(sig / 3600.0)
            var_one = 0.5 * sig_rad * sig_rad
            r0_m = LAMBDA_M / ((var_one / (0.358 * (LAMBDA_M / APERTURE_M) ** (1.0 / 3.0))) ** (3.0 / 5.0))
            fwhm_arcsec = float(np.degrees(0.98 * LAMBDA_M / r0_m) * 3600.0)
            pairs.append({
                "axis_deg": a * 45,
                "med_grad_a": med_a,
                "med_grad_b": med_b,
                "diam_resid_mad_arcsec": sig,
                "diam_resid_std_arcsec": std_raw,
                "r0_cm_est": r0_m * 100.0,
                "seeing_fwhm_arcsec_est": fwhm_arcsec,
            })
    return pairs


def save_plots(d, eph, q_score, keep_mask):
    t = d["t_rel_s"]
    v1 = d["video_id"] == 1
    v2 = d["video_id"] == 2

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, facecolor="#FFFFFF")
    fig.subplots_adjust(hspace=0.22, left=0.08, right=0.97, top=0.94, bottom=0.06)

    ax = axes[0]
    ax.plot(t[v1], q_score[v1], ".", ms=1.2, alpha=0.5, color="#1f77b4", label="RAW-001 (1644)")
    ax.plot(t[v2], q_score[v2], ".", ms=1.2, alpha=0.4, color="#d95f02", label="RAW-002 (7245)")
    ax.axhline(np.quantile(q_score[keep_mask], 0.85), color="#111", ls="--", lw=1, label="Top 15% threshold")
    ax.set_ylabel("Quality score\n(rank-avg)")
    ax.legend(frameon=False, loc="lower left", ncol=3, fontsize=8.5)
    ax.set_title("Lunar RAW8 Time-Series Diagnostics (Seestar S30 Pro, 2026-12-25 15:31–15:44 UTC)", fontsize=11)

    ax = axes[1]
    ax.plot(t[v1], d["disk_mean_g"][v1], lw=0.7, color="#1f77b4")
    ax.plot(t[v2], d["disk_mean_g"][v2], lw=0.7, color="#d95f02")
    ax.set_ylabel("Disk mean G\n(ADU, bg-sub)")

    ax = axes[2]
    ax.plot(t, d["cx"] - np.median(d["cx"][v2]), lw=0.8, label="Δcx (px)", color="#2ca02c")
    ax.plot(t, d["cy"] - np.median(d["cy"][v2]), lw=0.8, label="Δcy (px)", color="#9467bd")
    ax.set_ylabel("Centroid drift\n(px)")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5)

    ax = axes[3]
    ax.plot(t, eph["q_deg"] - eph["q_deg"][0], lw=1.3, color="#b22222", label="Δq parallactic angle (deg)")
    ax.set_ylabel("Field rotation\nΔq (deg)")
    ax.set_xlabel("Time since 2026-12-25T15:31:44.27Z (s)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)

    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(os.path.join(OUT_DIR, "timeseries_diagnostics.png"), dpi=160)
    plt.close(fig)

    # Limb gradient vs time (seeing trend)
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#FFFFFF")
    ax.plot(t[v1], d["limb_grad_mean"][v1], ".", ms=1.3, alpha=0.45, color="#1f77b4", label="RAW-001")
    ax.plot(t[v2], d["limb_grad_mean"][v2], ".", ms=1.3, alpha=0.35, color="#d95f02", label="RAW-002")
    ax.set_ylabel("Mean sunlit-limb gradient\n(ADU / half-res px)")
    ax.set_xlabel("Time since 2026-12-25T15:31:44.27Z (s)")
    ax.set_title("Instantaneous Lunar Limb Sharpness (Seeing Proxy)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "seeing_limb_sharpness.png"), dpi=160)
    plt.close(fig)


def main():
    d = load_csv(METRICS_CSV)
    eph = compute_ephemeris(d["t_rel_s"])
    valid = d["roi_valid"] > 0.5
    v1 = (d["video_id"] == 1) & valid
    v2 = (d["video_id"] == 2) & valid

    # Transparency filter: discard frames dimming >8% below video median (cloud/haze)
    med_g = float(np.median(d["disk_mean_g"][valid]))
    good_trans = valid & (d["disk_mean_g"] > 0.92 * med_g) & (d["disk_mean_g"] < 1.08 * med_g) & (d["sat_count"] == 0)

    # Composite quality score on Green plane (zero Bayer artifact!)
    q_score = np.zeros(len(d["global_idx"]), dtype=np.float64)
    if good_trans.sum() > 10:
        r_ten = rank_norm(d["tenengrad_g"][good_trans])
        r_lap = rank_norm(d["lapvar_g"][good_trans])
        r_hfr = rank_norm(d["hf_ratio_g"][good_trans])
        r_lmb = rank_norm(d["limb_grad_mean"][good_trans])
        q_score[good_trans] = 0.30 * r_ten + 0.20 * r_lap + 0.25 * r_hfr + 0.25 * r_lmb

    # Seeing estimation from differential opposite-limb motion on RAW-002 (stable tracking)
    seeing_v2 = estimate_seeing_from_limb(d, v2 & good_trans)
    seeing_v1 = estimate_seeing_from_limb(d, v1 & good_trans)

    # Save enriched CSV for GPU stage
    out_csv = os.path.join(OUT_DIR, "frame_table.csv")
    cols = [
        "global_idx", "video_id", "frame_idx", "t_rel_s",
        "bg_g1", "bg_r", "bg_b", "bg_g2",
        "std_g1", "std_r", "std_b", "std_g2",
        "cx", "cy", "crop_x0", "crop_y0",
        "disk_mean_g", "disk_mean_r", "disk_mean_b",
        "tenengrad_g", "lapvar_g", "hf_ratio_g", "limb_grad_mean",
        "sky_max_excess", "sky_max_x", "sky_max_y", "sky_outlier_cnt",
        "roi_valid",
    ]
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(cols + ["q_deg", "alt_deg", "az_deg", "dist_km", "ang_diam_arcsec", "good_trans", "q_score"]) + "\n")
        for i in range(len(d["global_idx"])):
            vals = [f"{int(d[c][i])}" if c in ("global_idx", "video_id", "frame_idx", "crop_x0", "crop_y0", "sky_max_excess", "sky_max_x", "sky_max_y", "sky_outlier_cnt", "roi_valid") else f"{d[c][i]:.6f}" for c in cols]
            vals += [
                f"{eph['q_deg'][i]:.6f}",
                f"{eph['alt_deg'][i]:.5f}",
                f"{eph['az_deg'][i]:.5f}",
                f"{eph['dist_km'][i]:.2f}",
                f"{eph['ang_diam_arcsec'][i]:.3f}",
                "1" if good_trans[i] else "0",
                f"{q_score[i]:.6f}",
            ]
            f.write(",".join(vals) + "\n")

    # Summary JSON
    top_out_idx = np.argsort(d["sky_max_excess"])[::-1][:10]
    outliers = [
        {
            "global_idx": int(d["global_idx"][i]),
            "video_id": int(d["video_id"][i]),
            "frame_idx": int(d["frame_idx"][i]),
            "t_rel_s": round(float(d["t_rel_s"][i]), 3),
            "excess_adu": int(d["sky_max_excess"][i]),
            "x": int(d["sky_max_x"][i]),
            "y": int(d["sky_max_y"][i]),
            "cnt_gt20": int(d["sky_outlier_cnt"][i]),
        }
        for i in top_out_idx
    ]
    summary = {
        "n_total": int(len(d["global_idx"])),
        "n_valid_roi": int(valid.sum()),
        "n_raw001_valid": int(v1.sum()),
        "n_raw002_valid": int(v2.sum()),
        "n_good_trans": int(good_trans.sum()),
        "n_saturated": int((d["sat_count"] > 0).sum()),
        "disk_mean_g_median": float(med_g),
        "disk_mean_g_p05_p95": [float(np.percentile(d["disk_mean_g"][valid], 5)), float(np.percentile(d["disk_mean_g"][valid], 95))],
        "bg_medians": {k: float(np.median(d[k][valid])) for k in ["bg_g1", "bg_r", "bg_b", "bg_g2"]},
        "read_noise_std_medians": {k: float(np.median(d[k][valid])) for k in ["std_g1", "std_r", "std_b", "std_g2"]},
        "halo_g_medians": {"left": float(np.median(d["halo_left_g"][valid])), "right": float(np.median(d["halo_right_g"][valid]))},
        "drift_raw001_px": {"x_span": float(np.ptp(d["cx"][v1])), "y_span": float(np.ptp(d["cy"][v1]))},
        "drift_raw002_px": {"x_span": float(np.ptp(d["cx"][v2])), "y_span": float(np.ptp(d["cy"][v2]))},
        "parallactic_rot_deg": {
            "raw001": float(eph["q_deg"][v1][-1] - eph["q_deg"][v1][0]),
            "raw002": float(eph["q_deg"][v2][-1] - eph["q_deg"][v2][0]),
            "total": float(eph["q_deg"][valid][-1] - eph["q_deg"][valid][0]),
        },
        "seeing_raw002_axes": seeing_v2,
        "seeing_raw001_axes": seeing_v1,
        "sky_max_outliers_top10": outliers,
        "top_10_sharpest_frames": [
            {
                "global_idx": int(d["global_idx"][i]),
                "video_id": int(d["video_id"][i]),
                "frame_idx": int(d["frame_idx"][i]),
                "q_score": round(float(q_score[i]), 4),
                "tenengrad_g": round(float(d["tenengrad_g"][i]), 2),
                "hf_ratio_g": round(float(d["hf_ratio_g"][i]), 4),
            }
            for i in np.argsort(q_score)[::-1][:10]
        ],
    }
    with open(os.path.join(OUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_plots(d, eph, q_score, good_trans)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
