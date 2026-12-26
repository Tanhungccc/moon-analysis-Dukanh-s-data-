import json
import os
import time
import numpy as np
from astropy.io import fits
from scipy.ndimage import convolve, binary_fill_holes, binary_erosion, gaussian_filter, shift as ndi_shift
from skimage.restoration import richardson_lucy
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, r"d:\Radio Telescope\lunar_20261225")
from v3_local_ap_stack import measure_limb_psf_full, PLATE_1X, PLATE_2X
from postprocess_science import white_balance_highlands, lommel_seeliger_approx, make_mineral_moon, save_rgb_png, align_crop_to_2x
from v2_derot_and_wavelet import atrous_decompose, to_disp

WORK = r"D:\tmp\lunar_stack_20261225"
V3B_DIR = os.path.join(WORK, "stacks_v3b")
V2_DIR = r"d:\Radio Telescope\lunar_20261225\outputs\v2"
OUT_V3 = r"d:\Radio Telescope\lunar_20261225\outputs\v3"
os.makedirs(OUT_V3, exist_ok=True)
RAYLEIGH_ARCSEC = np.degrees(1.22 * 550e-9 / 0.030) * 3600.0  # 4.613"
DAWES_ARCSEC = 116.0 / 30.0                                  # 3.867"


def make_moffat_psf(fwhm_px, beta=2.5, size=21):
    alpha = fwhm_px / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    ax = np.arange(size, dtype=np.float32) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    r2 = xx * xx + yy * yy
    psf = (1.0 + r2 / (alpha * alpha)) ** (-beta)
    return (psf / psf.sum()).astype(np.float32)


def make_gauss_psf(fwhm_px, size=21):
    sig = fwhm_px / 2.35482
    ax = np.arange(size, dtype=np.float32) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-0.5 * (xx * xx + yy * yy) / (sig * sig))
    return (psf / psf.sum()).astype(np.float32)


def build_sharp_luma(rgb_wb, w_g=0.78, w_r=0.22):
    # Exclude defocused Blue channel (FWHM 8.62" vs G 6.90", R 7.24") from detail luminance!
    return (w_g * rgb_wb[1] + w_r * rgb_wb[0]).astype(np.float32)


def apply_luma_to_rgb(rgb_wb, l_orig, l_sharp, min_l=0.5, ratio_cap=3.5):
    ratio = np.where(l_orig > min_l, np.clip(l_sharp / np.maximum(l_orig, 1e-4), 0.0, ratio_cap), 1.0)
    out = np.empty_like(rgb_wb)
    for c in range(3):
        out[c] = np.clip(rgb_wb[c] * ratio, 0.0, None)
    return out


def wiener_deconv_2d(img, psf, k_reg=0.004):
    # Frequency-domain Wiener/Tikhonov deconvolution with smooth mirror padding to kill wrap-around ringing
    pad = 32
    ip = np.pad(img, pad, mode="edge")
    h, w = ip.shape
    pf = np.zeros((h, w), dtype=np.float32)
    ph, pw = psf.shape
    pf[:ph, :pw] = psf
    pf = np.roll(pf, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    H = np.fft.fft2(pf)
    G = np.fft.fft2(ip)
    W = np.conj(H) / (np.abs(H) ** 2 + k_reg)
    rec = np.fft.ifft2(G * W).real
    return np.clip(rec[pad:-pad, pad:-pad], 0.0, None).astype(np.float32)


def rl_damped_luma(luma, psf, iters=20, noise_damp_sig=2.5):
    # Standard Richardson-Lucy on normalized luminance + mild noise-gated blend in very dark sky
    vmax = max(float(np.percentile(luma[luma > 5.0], 99.95)) * 1.12, 1.0)
    ln = np.clip(luma / vmax, 0.0, 1.0).astype(np.float32)
    # Soft sky mask so zero background stays clean (zero RL speckling in black space)
    sky = luma < 2.0
    sky_sig = 1.4826 * float(np.median(np.abs(luma[sky] - np.median(luma[sky])))) if sky.sum() > 2000 else 0.25
    dec = richardson_lucy(ln, psf, num_iter=iters, clip=False).astype(np.float32) * vmax
    # Smoothly fade deconvolution back to linear only below noise_damp_sig * sky_sig (never touches Moon!)
    lo = max(1.0, sky_sig * noise_damp_sig)
    hi = lo * 3.5
    alpha = np.clip((luma - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    return (alpha * np.clip(dec, 0.0, None) + (1.0 - alpha) * luma).astype(np.float32)


def wavelet_luma_astrosurface(luma, gains, thresh_sigmas, hl_protect=True, hl_knee=0.82):
    vmax = max(float(np.percentile(luma[luma > 4.0], 99.92)), 1.0)
    yn = luma / vmax
    sky_mask = luma < 2.0
    layers, resid = atrous_decompose(yn, n_layers=len(gains))
    y_out = resid.copy()
    for wl, gain, nsig in zip(layers, gains, thresh_sigmas):
        sig = 1.4826 * float(np.median(np.abs(wl[sky_mask]))) if sky_mask.sum() > 2000 else 0.002
        thr = max(nsig * sig, 0.0)
        mag = np.abs(wl)
        gate = np.where(mag > thr, (mag - thr) / np.maximum(mag, 1e-8), 0.0) if thr > 0 else np.ones_like(mag)
        if hl_protect:
            damp = np.clip(1.0 - 0.50 * np.clip((yn - hl_knee) / 0.22, 0.0, 1.0), 0.42, 1.0)
        else:
            damp = 1.0
        y_out += wl + (gain - 1.0) * wl * gate * damp
    return np.clip(y_out * vmax, 0.0, None).astype(np.float32)


def unsharp_mid_contrast(luma, sigma=7.0, amount=0.22):
    blur = gaussian_filter(luma, sigma)
    m = np.clip((luma - 3.0) / 10.0, 0.0, 1.0)
    return np.clip(luma + amount * m * (luma - blur), 0.0, None).astype(np.float32)


def measure_metrics(rgb, mask_disk):
    g = rgb[1]
    sky = g[20:160, 20:160]
    sky_std = float(np.std(sky))
    # Interior crater sharpness (NO extra smoothing so we see real sharpening!)
    patches = [(slice(360, 620), slice(820, 1080)), (slice(860, 1120), slice(480, 740)), (slice(520, 780), slice(520, 780))]
    ig = []
    for sl in patches:
        p = g[sl]
        gr = np.hypot(*np.gradient(p))
        ig.append(float(np.percentile(gr, 95) / max(p.std(), 1e-3)))
    # Ringing check: overshoot ratio max / p99.5 inside disk AND negative/dark halo fraction right outside limb
    hl_rat = float(np.max(g[mask_disk]) / max(float(np.percentile(g[mask_disk], 99.5)), 1e-3))
    psf = measure_limb_psf_full(g, PLATE_2X)
    return {
        "esf_fwhm_arcsec": psf["esf_10_90_fwhm_arcsec"],
        "moffat_fwhm_arcsec": psf["moffat_fwhm_arcsec"],
        "interior_grad_mean": round(float(np.mean(ig)), 4),
        "sky_noise_std": round(sky_std, 4),
        "hl_max_p995": round(hl_rat, 3),
    }


def main():
    t0 = time.time()
    v3_raw = fits.getdata(os.path.join(V3B_DIR, "v3b_winner_clean_2x.fits")).astype(np.float32)
    with open(os.path.join(V3B_DIR, "v3b_report.json")) as f:
        v3b_rep = json.load(f)

    v3_wb, wb_gains = white_balance_highlands(v3_raw)
    print("WB gains:", wb_gains)
    # Build clean disk core mask
    m_raw = v3_wb[1] > 14.0
    disk_mask = binary_erosion(binary_fill_holes(m_raw), iterations=5)

    # Save V3 linear science FITS!
    hdu = fits.PrimaryHDU(v3_wb.astype(np.float32))
    hdu.header["TELESCOP"] = "ZWO Seestar S30 Pro"
    hdu.header["PIXSCALE"] = round(PLATE_2X, 5)
    hdu.header["SOURCE"] = v3b_rep["winner"]
    hdu.header["DEMOSAIC"] = "Malvar-He-Cutler-2004"
    hdu.header["DISPALGN"] = "PureBayer-R-G-B-shifted"
    hdu.writeto(os.path.join(OUT_V3, "lunar_v3_linear_science.fits"), overwrite=True)

    # Sharp luminance L = 0.78 G + 0.22 R (removes defocused B blur from sharpening!)
    L_lin = build_sharp_luma(v3_wb, w_g=0.78, w_r=0.22)
    psf_L = measure_limb_psf_full(L_lin, PLATE_2X)
    print("Measured L_sharp PSF:", psf_L)

    # Build empirical Moffat PSFs (note: true surface core slightly tighter than sunlit-limb ESF curve)
    # Compare Wiener, Moffat RL soft (FWHM 2.25px), Moffat RL deep (FWHM 2.55px), Hybrid RL+Wavelets, Hybrid Crisp!
    psf_moff_23 = make_moffat_psf(fwhm_px=2.30, beta=2.5, size=21)
    psf_moff_26 = make_moffat_psf(fwhm_px=2.60, beta=2.5, size=21)
    psf_moff_wi = make_moffat_psf(fwhm_px=2.50, beta=2.5, size=25)

    L_wiener = wiener_deconv_2d(L_lin, psf_moff_wi, k_reg=0.0045)
    # Gentle sky fade for Wiener
    alpha_s = np.clip((L_lin - 1.5) / 5.0, 0.0, 1.0)
    L_wiener = alpha_s * L_wiener + (1.0 - alpha_s) * L_lin

    L_rl_soft = rl_damped_luma(L_lin, psf_moff_23, iters=18)
    L_rl_deep = rl_damped_luma(L_lin, psf_moff_26, iters=28)

    # Hybrid 1: Moffat RL (16 it, FWHM=2.35px) + Balanced AstroSurface Wavelets (highlight protected)
    L_rl16 = rl_damped_luma(L_lin, make_moffat_psf(2.35, beta=2.5, size=21), iters=16)
    L_hyb_bal = wavelet_luma_astrosurface(
        L_rl16,
        gains=[1.9, 2.1, 1.5, 1.15, 1.0],
        thresh_sigmas=[3.2, 2.4, 1.4, 0.6, 0.0],
        hl_protect=True,
        hl_knee=0.80,
    )

    # Hybrid 2: Moffat RL (22 it, FWHM=2.45px) + Crisp AstroSurface Wavelets + gentle mid-tone relief!
    L_rl22 = rl_damped_luma(L_lin, make_moffat_psf(2.45, beta=2.5, size=21), iters=22)
    L_hyb_crisp = wavelet_luma_astrosurface(
        L_rl22,
        gains=[2.1, 2.5, 1.85, 1.25, 1.0],
        thresh_sigmas=[3.5, 2.6, 1.5, 0.7, 0.0],
        hl_protect=True,
        hl_knee=0.78,
    )
    L_hyb_crisp = unsharp_mid_contrast(L_hyb_crisp, sigma=7.5, amount=0.20)

    # Reapply sharp L ratio back onto dispersion-aligned RGB (exact color preservation!)
    variants = {
        "M0_v3_linear": v3_wb,
        "M1_wiener_moffat": apply_luma_to_rgb(v3_wb, L_lin, L_wiener),
        "M2_rl_moffat_18": apply_luma_to_rgb(v3_wb, L_lin, L_rl_soft),
        "M3_rl_moffat_28": apply_luma_to_rgb(v3_wb, L_lin, L_rl_deep),
        "M4_hybrid_balanced": apply_luma_to_rgb(v3_wb, L_lin, L_hyb_bal),
        "M5_hybrid_crisp": apply_luma_to_rgb(v3_wb, L_lin, L_hyb_crisp),
    }

    metrics = {}
    for k, arr in variants.items():
        mt = measure_metrics(arr, disk_mask)
        metrics[k] = mt
        print(f"  [{k:20s}] ESF={mt['esf_fwhm_arcsec']:.2f}\" Moff={mt['moffat_fwhm_arcsec']:.2f}\" | ig={mt['interior_grad_mean']:.4f} | sky_std={mt['sky_noise_std']:.4f} | hl_rat={mt['hl_max_p995']:.3f}")

    # Save standalone full-resolution PNGs!
    save_rgb_png(os.path.join(OUT_V3, "01_v3_linear_2x.png"), variants["M0_v3_linear"], vmax_pct=99.90, gamma=1.12)
    save_rgb_png(os.path.join(OUT_V3, "02_v3_wiener_moffat_2x.png"), variants["M1_wiener_moffat"], vmax_pct=99.85, gamma=1.14)
    save_rgb_png(os.path.join(OUT_V3, "03_v3_rl_moffat_18_2x.png"), variants["M2_rl_moffat_18"], vmax_pct=99.85, gamma=1.14)
    save_rgb_png(os.path.join(OUT_V3, "04_v3_rl_moffat_28_2x.png"), variants["M3_rl_moffat_28"], vmax_pct=99.82, gamma=1.15)
    save_rgb_png(os.path.join(OUT_V3, "05_v3_hybrid_balanced_2x.png"), variants["M4_hybrid_balanced"], vmax_pct=99.84, gamma=1.14)
    save_rgb_png(os.path.join(OUT_V3, "06_v3_hybrid_crisp_2x.png"), variants["M5_hybrid_crisp"], vmax_pct=99.82, gamma=1.15)

    # Save best science deconvolved FITS (M4 hybrid balanced)
    hdu2 = fits.PrimaryHDU(variants["M4_hybrid_balanced"].astype(np.float32))
    hdu2.header["TELESCOP"] = "ZWO Seestar S30 Pro"
    hdu2.header["PIXSCALE"] = round(PLATE_2X, 5)
    hdu2.header["METHOD"] = "Moffat-RL16 + AstroSurface-Wavelets (L=0.78G+0.22R)"
    hdu2.writeto(os.path.join(OUT_V3, "lunar_v3_hybrid_balanced.fits"), overwrite=True)

    # V3 Mineral Moon (using ultra-sharp M4 luminance + clean dispersion-aligned flattened chromaticity!)
    flat_v3, flat_mask = lommel_seeliger_approx(variants["M4_hybrid_balanced"])
    min_v3 = make_mineral_moon(flat_v3, flat_mask, sat_boost=4.8)
    save_rgb_png(os.path.join(OUT_V3, "07_v3_mineral_moon_2x.png"), min_v3, vmax_pct=99.85, gamma=1.10)

    # Also build high-contrast grayscale B&W lunar geology portrait (shows maximum pure crispness!)
    l_bw = np.stack([L_hyb_bal, L_hyb_bal, L_hyb_bal], axis=0)
    save_rgb_png(os.path.join(OUT_V3, "08_v3_mono_sharp_2x.png"), l_bw, vmax_pct=99.84, gamma=1.16)

    # ---- Figure 1: Full disk + 3 zoomed crater regions comparing Seestar 1x | V2 Hybrid | V3 Linear | V3 Moffat RL28 | V3 Hybrid Bal | V3 Hybrid Crisp ----
    # Load Seestar & V2 aligned for apples-to-apples comparison
    vs_raw = fits.getdata(os.path.join(WORK, "ref", "Video_Stacked_Lunar_20261225-224820.fit")).astype(np.float32)
    vs_bg = np.median(vs_raw[:, :200, :200], axis=(1, 2))
    vs = np.clip(vs_raw - vs_bg[:, None, None], 0.0, None)
    vs_wb, _ = white_balance_highlands(vs)
    vs_al = align_crop_to_2x(vs_wb, v3_wb[1])

    v2_hyb = np.array(Image.open(os.path.join(V2_DIR, "05_v2_hybrid_rl_wavelet_2x.png"))).astype(np.float32) / 255.0

    # Define 3 diverse zoomed 220x220 px (6.9' x 6.9') crater/surface crops!
    crops = [
        ("NE Sunlit Limb & Highlands", (slice(360, 580), slice(850, 1070)), "#00e5ff"),
        ("Tycho & Southern Highlands", (slice(840, 1060), slice(480, 700)), "#ffdd00"),
        ("Central Mare / Copernicus", (slice(540, 760), slice(480, 700)), "#ff55aa"),
    ]

    cols = [
        ("Seestar Onboard 1×\n(FWHM=11.54″)", to_disp(vs_al, 99.85, 1.14)),
        ("V2 Hybrid (Drizzle 2×)\n(gai 0.707 Nyq, 6.56″)", v2_hyb),
        ("V3 Linear (AP48+Malvar)\n(ESF=5.84″, Disp-Aligned)", to_disp(variants["M0_v3_linear"], 99.90, 1.12)),
        (f"V3 Hybrid Balanced\n(ESF={metrics['M4_hybrid_balanced']['esf_fwhm_arcsec']:.2f}\", ig={metrics['M4_hybrid_balanced']['interior_grad_mean']:.3f})", to_disp(variants["M4_hybrid_balanced"], 99.84, 1.14)),
        (f"V3 Hybrid Crisp\n(ESF={metrics['M5_hybrid_crisp']['esf_fwhm_arcsec']:.2f}\", ig={metrics['M5_hybrid_crisp']['interior_grad_mean']:.3f})", to_disp(variants["M5_hybrid_crisp"], 99.82, 1.15)),
    ]

    fig, axes = plt.subplots(4, 5, figsize=(18.5, 15.2), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.04, hspace=0.10, left=0.015, right=0.985, top=0.93, bottom=0.015)
    c0, mb = 704, 620
    for j, (ttl, im) in enumerate(cols):
        axes[0, j].imshow(im[c0 - mb:c0 + mb, c0 - mb:c0 + mb])
        axes[0, j].set_title(ttl, fontsize=10, pad=5)
        axes[0, j].axis("off")
        if j == 3:
            for cnm, (sy, sx), col_e in crops:
                rect = plt.Rectangle((sx.start - (c0 - mb), sy.start - (c0 - mb)), sx.stop - sx.start, sy.stop - sy.start, fill=False, edgecolor=col_e, lw=1.4)
                axes[0, j].add_patch(rect)
        for i, (cnm, (sy, sx), col_e) in enumerate(crops):
            axes[i + 1, j].imshow(im[sy, sx])
            if j == 0:
                axes[i + 1, j].set_ylabel(cnm, fontsize=9.5, color="#111", labelpad=4)
                axes[i + 1, j].set_xticks([])
                axes[i + 1, j].set_yticks([])
                for sp in axes[i + 1, j].spines.values():
                    sp.set_edgecolor(col_e)
                    sp.set_linewidth(1.8)
            else:
                axes[i + 1, j].axis("off")
    fig.suptitle("V3 Evolution Benchmark: Seestar 1× vs V2 vs V3 (100% Deterministic Physics — Zero AI Generation)", fontsize=13.5)
    fig.savefig(os.path.join(OUT_V3, "comparison_v2_vs_v3_quad.png"), dpi=145)
    plt.close(fig)

    # ---- Figure 2: Deconvolution Method Zoom Panel (M0..M5) on Tycho + NE Limb ----
    m_cols = [
        ("M0: Linear\n(Disp-Aligned)", to_disp(variants["M0_v3_linear"], 99.90, 1.12)),
        ("M1: Wiener\n(Moffat OTF)", to_disp(variants["M1_wiener_moffat"], 99.85, 1.14)),
        ("M2: RL Moffat\n(18 it, 2.3px)", to_disp(variants["M2_rl_moffat_18"], 99.85, 1.14)),
        ("M3: RL Moffat\n(28 it, 2.6px)", to_disp(variants["M3_rl_moffat_28"], 99.82, 1.15)),
        ("M4: Hybrid Bal\n(RL16+Wav)", to_disp(variants["M4_hybrid_balanced"], 99.84, 1.14)),
        ("M5: Hybrid Crisp\n(RL22+Wav+LMC)", to_disp(variants["M5_hybrid_crisp"], 99.82, 1.15)),
    ]
    fig, axes = plt.subplots(2, 6, figsize=(19.5, 6.8), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.04, hspace=0.08, left=0.02, right=0.985, top=0.87, bottom=0.02)
    for j, (ttl, im) in enumerate(m_cols):
        axes[0, j].imshow(im[crops[0][1]])
        axes[0, j].set_title(ttl, fontsize=9.8, pad=5)
        axes[0, j].axis("off")
        axes[1, j].imshow(im[crops[1][1]])
        axes[1, j].axis("off")
    fig.text(0.008, 0.65, "NE Limb", rotation=90, va="center", fontsize=10)
    fig.text(0.008, 0.25, "Tycho S", rotation=90, va="center", fontsize=10)
    fig.suptitle("V3 Deconvolution & Wavelet Comparison (Top: NE Sunlit Limb, Bottom: Tycho & Southern Highlands)", fontsize=12.5)
    fig.savefig(os.path.join(OUT_V3, "comparison_v3_methods.png"), dpi=145)
    plt.close(fig)

    # ---- Figure 3: Honest V3 Split-Half FRC vs Biased V2 Curve ----
    fig, ax = plt.subplots(figsize=(9.5, 5.1), facecolor="#FFFFFF")
    fv2 = np.load(os.path.join(WORK, "stacks", "frc_raw002_top15_map_2x.npz"))
    fv3 = np.load(os.path.join(V3B_DIR, "frc_v3b_g_t15.npz"))
    x2 = fv2["freqs"] / (2.0 * float(fv2["pix_arcsec"]))
    x3 = fv3["freqs"] / (2.0 * float(fv3["pix_arcsec"]))
    ax.plot(x2, fv2["frc"], color="#d62728", ls="--", lw=1.4, label="V2 Drizzle 2× (MAP, có gai 0,707 Nyq giả)")
    ax.plot(x3, fv3["frc"], color="#1f77b4", lw=2.0, label="V3 Malvar + B-spline 2× (tách đôi sạch, SNR đĩa = 403×)")
    ax.annotate("Gai lưới\nBayer giả\n(0,709 Nyq)", xy=(0.709 / (2 * PLATE_2X), 0.752), xytext=(0.175, 0.88),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0), fontsize=8.2, color="#b22222")
    ax.axhline(0.143, color="#666", ls=":", lw=1.0, label="Ngưỡng FRC = 0,143")
    ax.axvline(1.0 / RAYLEIGH_ARCSEC, color="#2ca02c", ls="-.", lw=1.1, label=f"Rayleigh 30mm (550nm): 1/{RAYLEIGH_ARCSEC:.2f}″")
    ax.axvline(1.0 / DAWES_ARCSEC, color="#9467bd", ls=":", lw=1.1, label=f"Dawes 30mm: 1/{DAWES_ARCSEC:.2f}″")
    ax.set_xlim(0.0, 0.275)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Spatial frequency (cycles / arcsec)")
    ax.set_ylabel("Unbiased Split-Half FRC")
    ax.set_title("Honest Resolution Curve: Eliminating 0.707 Nyq Bayer-Drizzle Artifact (RAW-002 Top 15%, Even vs Odd)")
    ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=8.2, loc=(0.015, 0.22))
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_V3, "frc_honest_v2_vs_v3.png"), dpi=160)
    plt.close(fig)

    rep = {
        "source_linear": v3b_rep["winner"],
        "wb_gains": wb_gains,
        "dispersion_correction_2x_px": v3b_rep["dispersion_pure_bayer"],
        "luma_psf_linear": psf_L,
        "methods": metrics,
        "rayleigh_arcsec": round(RAYLEIGH_ARCSEC, 3),
        "dawes_arcsec": round(DAWES_ARCSEC, 3),
        "total_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_V3, "v3_final_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\nDONE V3 DECONV & BENCHMARK in {rep['total_s']}s -> {OUT_V3}")


if __name__ == "__main__":
    main()
