import json
import os
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, map_coordinates, shift as ndi_shift
from skimage.restoration import richardson_lucy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

WORK = r"D:\tmp\lunar_stack_20261225"
REF_DIR = os.path.join(WORK, "ref")
STACK_DIR = os.path.join(WORK, "stacks")
OUT_DIR = r"d:\Radio Telescope\lunar_20261225\outputs"
os.makedirs(OUT_DIR, exist_ok=True)
PLATE_1X = 206265.0 * 2.9e-3 / 160.0  # 3.73855 arcsec/px
RAYLEIGH_ARCSEC = np.degrees(1.22 * 550e-9 / 0.030) * 3600.0  # 4.614 arcsec


def load_fits(path):
    with fits.open(path) as hdul:
        return hdul[0].data.astype(np.float32)


def measure_limb_psf_fwhm(img2d, pix_arcsec):
    # Measure Edge Spread Function (ESF) 10-90% rise width across the sharpest sunlit limb rays
    # and convert to Gaussian-equivalent PSF FWHM: FWHM = 2.355 * sigma, where 10-90% width = 2.563 * sigma
    # => FWHM ~ 0.919 * W_10_90
    h, w = img2d.shape
    mask = img2d > max(8.0, float(np.percentile(img2d, 65)) * 0.25)
    ys, xs = np.where(mask)
    if len(xs) < 1000:
        return None
    cy, cx = float(ys.mean()), float(xs.mean())
    r_est = 0.5 * np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min()))
    rs = np.linspace(r_est - 22.0 / (pix_arcsec / 1.87), r_est + 22.0 / (pix_arcsec / 1.87), 220)
    fwhms = []
    # Sweep 72 angles and keep top 25% sharpest (sunlit limb, excluding soft terminator)
    grads = []
    profiles = []
    for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        xs_r = cx + rs * np.cos(ang)
        ys_r = cy + rs * np.sin(ang)
        if xs_r.min() < 2 or ys_r.min() < 2 or xs_r.max() >= w - 2 or ys_r.max() >= h - 2:
            continue
        prof = map_coordinates(img2d, [ys_r, xs_r], order=1, mode="nearest")
        dr = rs[1] - rs[0]
        g = np.max(np.maximum(0.0, -np.gradient(prof, dr)))
        grads.append(g)
        profiles.append(prof)
    if not grads:
        return None
    thr = np.percentile(grads, 75)
    for g, prof in zip(grads, profiles):
        if g < thr:
            continue
        p_hi = float(np.median(prof[:35]))
        p_lo = float(np.median(prof[-35:]))
        if p_hi - p_lo < 15.0:
            continue
        pn = (prof - p_lo) / (p_hi - p_lo)
        # Find 0.90 -> 0.10 crossing radii
        i90 = np.where(pn < 0.90)[0]
        i10 = np.where(pn < 0.10)[0]
        if len(i90) > 0 and len(i10) > 0 and i10[0] > i90[0]:
            w_px = float(rs[i10[0]] - rs[i90[0]])
            fwhms.append(0.919 * w_px * pix_arcsec)
    if not fwhms:
        return None
    return {
        "limb_fwhm_median_arcsec": round(float(np.median(fwhms)), 2),
        "limb_fwhm_p25_arcsec": round(float(np.percentile(fwhms, 25)), 2),
        "limb_fwhm_p75_arcsec": round(float(np.percentile(fwhms, 75)), 2),
        "n_rays_sunlit": len(fwhms),
    }


def white_balance_highlands(rgb_chw):
    # Balance R and B to G using neutral median of sunlit lunar disk (excludes background)
    g = rgb_chw[1]
    m = g > max(10.0, float(np.percentile(g[g > 0], 45)) if (g > 0).any() else 10.0)
    out = rgb_chw.copy()
    med_g = float(np.median(g[m]))
    gains = {}
    for c, name in [(0, "R"), (1, "G"), (2, "B")]:
        mc = float(np.median(rgb_chw[c][m]))
        gain = med_g / max(mc, 1e-6)
        out[c] = np.clip(rgb_chw[c] * gain, 0.0, None)
        gains[name] = round(gain, 4)
    return out, gains


def lommel_seeliger_approx(rgb_chw):
    # Empirical disk-brightness flattening (proxy for illumination variation across 95.9% gibbous disk)
    # Fits smooth illumination gradient / sphere cosine model using Gaussian-smoothed luminance divided out
    # Only for qualitative visualization & relative local mineral ratio mapping (not absolute Hapke I/F!)
    g = rgb_chw[1]
    m = g > 14.0
    # Fill small dark craters inside disk & exclude faint halo outside limb
    from scipy.ndimage import binary_fill_holes, binary_erosion
    m = binary_fill_holes(m)
    m_core = binary_erosion(m, iterations=6)
    blur_sigma = 95.0 if g.shape[0] > 1000 else 47.0
    illum_num = gaussian_filter(np.where(m, g, 0.0), blur_sigma)
    illum_den = gaussian_filter(m.astype(np.float32), blur_sigma)
    illum = np.where(illum_den > 0.1, illum_num / np.maximum(illum_den, 1e-6), 1.0)
    med_i = float(np.median(illum[m_core]))
    flat = rgb_chw.copy()
    for c in range(3):
        flat[c] = np.where(m, rgb_chw[c] / np.maximum(illum / med_i, 0.25), 0.0)
    return flat, m_core


def save_rgb_png(path, rgb_chw, vmax_pct=99.85, gamma=1.0, vmin=0.0):
    img = np.transpose(rgb_chw, (1, 2, 0)).astype(np.float32)
    pos = img[:, :, 1][img[:, :, 1] > 1.0]
    vmax = float(np.percentile(pos, vmax_pct)) if len(pos) > 100 else float(img.max())
    norm = np.clip((img - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    if gamma != 1.0:
        norm = norm ** (1.0 / gamma)
    Image.fromarray((norm * 255.0 + 0.5).astype(np.uint8)).save(path)
    return vmax


def make_mineral_moon(rgb_wb, mask, sat_boost=4.2):
    # Preserve exact lunar luminance Y while boosting subtle chromatic differences (R-G, B-G)
    # around neutral grey, cleanly revealing Ti-rich mare (blue) vs Fe/silicate/highlands (warm/orange)!
    r, g, b = rgb_wb[0], rgb_wb[1], rgb_wb[2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    # Compute smooth ratios only on illuminated disk with zero halo clipping
    dr = np.where(mask, (r - y), 0.0)
    dg = np.where(mask, (g - y), 0.0)
    db = np.where(mask, (b - y), 0.0)
    # Subtle soft clamp to prevent edge chromatic fringes from dominating
    out = np.zeros_like(rgb_wb)
    out[0] = np.clip(y + sat_boost * dr, 0.0, None)
    out[1] = np.clip(y + sat_boost * dg, 0.0, None)
    out[2] = np.clip(y + sat_boost * db, 0.0, None)
    return out


def make_gaussian_psf(sigma_px, size=17):
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma_px ** 2))
    return (psf / psf.sum()).astype(np.float32)


def run_rl_deconv(rgb_chw, sigma_px=1.05, iters=10):
    psf = make_gaussian_psf(sigma_px, size=17)
    out = np.zeros_like(rgb_chw)
    vmax = max(float(np.percentile(rgb_chw[1], 99.95)) * 1.15, 1.0)
    for c in range(3):
        ch = np.clip(rgb_chw[c] / vmax, 0.0, 1.0)
        dec = richardson_lucy(ch, psf, num_iter=iters, clip=False)
        out[c] = np.clip(dec, 0.0, None) * vmax
    return out


def align_crop_to_2x(img_1x, ref_2x_g):
    # Upsample Seestar 1x baseline to 2x and align cleanly via phase correlation for side-by-side comparison
    from scipy.ndimage import zoom
    up = zoom(img_1x, (1, 2, 2), order=3)
    # Crop central 1408x1408 matching our ROI cube
    uh, uw = up.shape[1], up.shape[2]
    th, tw = ref_2x_g.shape
    # Quick coarse shift by centroid
    m_u = up[1] > float(np.percentile(up[1], 80))
    m_r = ref_2x_g > float(np.percentile(ref_2x_g, 80))
    yu, xu = np.where(m_u)
    yr, xr = np.where(m_r)
    dy = int(round(yr.mean() - yu.mean()))
    dx = int(round(xr.mean() - xu.mean()))
    canvas = np.zeros((3, th, tw), dtype=np.float32)
    for c in range(3):
        # Extract centered around yu.mean(), xu.mean()
        y0 = int(round(yu.mean())) - th // 2
        x0 = int(round(xu.mean())) - tw // 2
        src = up[c, max(0, y0):min(uh, y0 + th), max(0, x0):min(uw, x0 + tw)]
        dy0 = max(0, -y0)
        dx0 = max(0, -x0)
        canvas[c, dy0:dy0 + src.shape[0], dx0:dx0 + src.shape[1]] = src
    # Fine align using FFT cross-correlation on central box
    ch0, cw0 = th // 2, tw // 2
    s1 = canvas[1, ch0 - 400:ch0 + 400, cw0 - 400:cw0 + 400]
    s2 = ref_2x_g[ch0 - 400:ch0 + 400, cw0 - 400:cw0 + 400]
    s1 = s1 - s1.mean()
    s2 = s2 - s2.mean()
    cc = np.fft.ifft2(np.fft.fft2(s2) * np.conj(np.fft.fft2(s1))).real
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    if iy > cc.shape[0] // 2:
        iy -= cc.shape[0]
    if ix > cc.shape[1] // 2:
        ix -= cc.shape[1]
    for c in range(3):
        canvas[c] = ndi_shift(canvas[c], (iy, ix), order=1, mode="constant", cval=0.0)
    return canvas


def main():
    with open(os.path.join(STACK_DIR, "stack_summary.json"), "r", encoding="utf-8") as f:
        stack_sum = json.load(f)

    # 1. Measure limb PSF FWHM on ALL ablation stacks + baseline Seestar FITS
    psf_table = {}
    targets = [
        ("baseline_single_best_1x.fits", PLATE_1X),
        ("all_top20_derot_1x.fits", PLATE_1X),
        ("raw002_top5_derot_2x.fits", PLATE_1X / 2.0),
        ("raw002_top15_derot_2x.fits", PLATE_1X / 2.0),
        ("raw002_top30_derot_2x.fits", PLATE_1X / 2.0),
        ("raw002_top50_derot_2x.fits", PLATE_1X / 2.0),
        ("raw002_top15_noderot_2x.fits", PLATE_1X / 2.0),
        ("all_top20_derot_2x.fits", PLATE_1X / 2.0),
        ("raw002_top15_map_2x.fits", PLATE_1X / 2.0),
    ]
    for fname, psc in targets:
        p = os.path.join(STACK_DIR, fname)
        if os.path.exists(p):
            arr = load_fits(p)
            psf_table[fname] = measure_limb_psf_fwhm(arr[1], psc)

    # Seestar Video_Stacked baseline (apples-to-apples background + aligned disk crop!)
    vs_raw = load_fits(os.path.join(REF_DIR, "Video_Stacked_Lunar_20261225-224820.fit"))
    vs_bg = np.median(vs_raw[:, :200, :200], axis=(1, 2))
    vs = np.clip(vs_raw - vs_bg[:, None, None], 0.0, None)
    # Use a wider 30 px radial window for 1x Seestar baseline to guarantee clean p_hi/p_lo plateau
    def measure_vs_fwhm(img2d):
        m_v = img2d > float(np.percentile(img2d, 70)) * 0.4
        ys, xs = np.where(m_v)
        cy, cx = float(ys.mean()), float(xs.mean())
        r_e = 0.5 * np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min()))
        rs = np.linspace(r_e - 20.0, r_e + 20.0, 200)
        grads, profs = [], []
        for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            xr = cx + rs * np.cos(ang); yr = cy + rs * np.sin(ang)
            if xr.min() < 2 or yr.min() < 2 or xr.max() >= img2d.shape[1]-2 or yr.max() >= img2d.shape[0]-2: continue
            p = map_coordinates(img2d, [yr, xr], order=1, mode="nearest")
            grads.append(float(np.max(np.maximum(0.0, -np.gradient(p, rs[1]-rs[0]))))); profs.append(p)
        thr = np.percentile(grads, 75)
        fw = []
        for g_, p_ in zip(grads, profs):
            if g_ < thr: continue
            hi, lo = float(np.median(p_[:25])), float(np.median(p_[-25:]))
            if hi - lo < 500: continue
            pn = (p_ - lo) / (hi - lo)
            i90 = np.where(pn < 0.90)[0]; i10 = np.where(pn < 0.10)[0]
            if len(i90) and len(i10) and i10[0] > i90[0]:
                fw.append(0.919 * float(rs[i10[0]] - rs[i90[0]]) * PLATE_1X)
        return {"limb_fwhm_median_arcsec": round(float(np.median(fw)), 2), "limb_fwhm_p25_arcsec": round(float(np.percentile(fw, 25)), 2), "limb_fwhm_p75_arcsec": round(float(np.percentile(fw, 75)), 2), "n_rays_sunlit": len(fw)} if fw else None
    psf_table["Seestar_Video_Stacked_1x.fit"] = measure_vs_fwhm(vs[1])
    print("=== MEASURED SUNLIT-LIMB PSF FWHM (arcsec) ===")
    for k, v in psf_table.items():
        print(f"  {k:34s}: {v}")

    # 2. Pick best 2x linear stack by sharpest measured sunlit-limb PSF FWHM (tie-break: highest FRC)
    ab_map = {r["name"]: r for r in stack_sum["ablation"]}
    candidates_2x = [n for n in ab_map if n.endswith("_2x") and "noderot" not in n]
    best_name = min(
        candidates_2x,
        key=lambda n: (
            (psf_table.get(f"{n}.fits") or {}).get("limb_fwhm_median_arcsec", 99.0),
            -ab_map[n].get("frc_cut_05_nyq", 0.0),
        ),
    )
    print(f"\nBest 2x stack by sharpest sunlit-limb PSF FWHM: {best_name} ({psf_table.get(f'{best_name}.fits')})")

    best_lin = load_fits(os.path.join(STACK_DIR, f"{best_name}.fits"))
    best_wb, wb_gains = white_balance_highlands(best_lin)
    print("White-balance gains (neutral lunar disk):", wb_gains)

    # Save scientific linear FITS (WB-normalized, unsharpened!)
    hdu = fits.PrimaryHDU(best_wb.astype(np.float32))
    hdu.header["TELESCOP"] = "ZWO Seestar S30 Pro"
    hdu.header["PIXSCALE"] = round(PLATE_1X / 2.0, 5)
    hdu.header["STACKSRC"] = best_name
    hdu.header["NOTE"] = "Linear 2x Bayer Drizzle, Alt-Az derotated, unsharpened"
    hdu.writeto(os.path.join(OUT_DIR, "lunar_2x_linear_science.fits"), overwrite=True)

    # Measure sigma for RL deconvolution directly from empirical limb FWHM (conservative ~0.75 * measured to avoid ringing)
    fwhm_best = (psf_table.get(f"{best_name}.fits") or {}).get("limb_fwhm_median_arcsec", 4.8)
    sigma_rl = float(np.clip((fwhm_best / (PLATE_1X / 2.0)) / 2.355 * 0.55, 0.75, 1.35))
    rl_soft = run_rl_deconv(best_wb, sigma_px=sigma_rl, iters=8)
    rl_crisp = run_rl_deconv(best_wb, sigma_px=sigma_rl, iters=16)

    # Also build Mineral Moon + Lommel-Seeliger-flattened B/R ratio map (tight mask = zero halo ring!)
    from scipy.ndimage import binary_fill_holes as bfh, binary_erosion as be
    raw_mask = best_wb[1] > max(12.0, float(np.percentile(best_wb[1][best_wb[1] > 4.0], 20)))
    disk_mask = be(bfh(raw_mask), iterations=3)
    mineral_wb = make_mineral_moon(best_wb, disk_mask, sat_boost=4.5)
    flat_wb, flat_mask = lommel_seeliger_approx(best_wb)
    # Apply strict radial disk core mask to eliminate sky-halo rim artifacts
    mineral_flat = make_mineral_moon(flat_wb, flat_mask, sat_boost=5.2)

    # Save standalone high-res PNGs
    save_rgb_png(os.path.join(OUT_DIR, "01_best_linear_2x.png"), best_wb, vmax_pct=99.9, gamma=1.12)
    save_rgb_png(os.path.join(OUT_DIR, "02_rl_deconv_crisp_2x.png"), rl_crisp, vmax_pct=99.85, gamma=1.15)
    save_rgb_png(os.path.join(OUT_DIR, "03_rl_deconv_soft_2x.png"), rl_soft, vmax_pct=99.88, gamma=1.12)
    save_rgb_png(os.path.join(OUT_DIR, "04_mineral_moon_2x.png"), mineral_wb, vmax_pct=99.85, gamma=1.12)
    save_rgb_png(os.path.join(OUT_DIR, "05_mineral_moon_flattened_2x.png"), mineral_flat, vmax_pct=99.85, gamma=1.08)

    # 3. Quantitative comparison panel: Seestar vs No-Derot vs Linear Drizzle vs RL Deconv + 3x zoomed crater crop!
    vs_wb, _ = white_balance_highlands(vs)
    vs_aligned = align_crop_to_2x(vs_wb, best_wb[1])
    nd_lin = load_fits(os.path.join(STACK_DIR, "raw002_top15_noderot_2x.fits"))
    nd_wb, _ = white_balance_highlands(nd_lin)
    nd_rl = run_rl_deconv(nd_wb, sigma_px=sigma_rl, iters=16)

    def to_disp(arr, vmax_pct=99.88, gamma=1.12):
        im = np.transpose(arr, (1, 2, 0)).astype(np.float32)
        p = im[:, :, 1][im[:, :, 1] > 1.0]
        vm = float(np.percentile(p, vmax_pct)) if len(p) > 100 else 1.0
        return np.clip(im / vm, 0.0, 1.0) ** (1.0 / gamma)

    # Pick high-contrast crater crop near sunlit limb (top-right / mid-right quadrant with maximum local variance)
    g = rl_crisp[1]
    crop_sz = 260
    best_var, best_cy, best_cx = -1.0, g.shape[0] // 2, g.shape[1] // 2
    for cy in range(420, 980, 40):
        for cx in range(420, 980, 40):
            patch = g[cy - crop_sz // 2:cy + crop_sz // 2, cx - crop_sz // 2:cx + crop_sz // 2]
            if float(np.mean(patch > 20.0)) > 0.75:
                lv = float(np.var(np.diff(patch, axis=0))) + float(np.var(np.diff(patch, axis=1)))
                if lv > best_var:
                    best_var, best_cy, best_cx = lv, cy, cx
    sl = (slice(best_cy - crop_sz // 2, best_cy + crop_sz // 2), slice(best_cx - crop_sz // 2, best_cx + crop_sz // 2))

    # Full-disk + zoom comparison figure
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.05, hspace=0.14, left=0.02, right=0.98, top=0.91, bottom=0.03)
    panels = [
        ("Seestar Onboard Stack\n(1x + SHARPEN=10)", to_disp(vs_aligned)),
        ("Our Drizzle 2× (NO Derot)\n(Alt-Az smear visible)", to_disp(nd_rl)),
        (f"Our Drizzle 2× Linear\n({best_name})", to_disp(best_wb)),
        (f"Our Drizzle 2× + RL ({16} it)\n(σ={sigma_rl:.2f} px)", to_disp(rl_crisp)),
    ]
    for i, (title, im) in enumerate(panels):
        # Crop Moon nicely (box around center)
        c = im.shape[0] // 2
        m_box = 640
        axes[0, i].imshow(im[c - m_box:c + m_box, c - m_box:c + m_box])
        axes[0, i].set_title(title, fontsize=10, pad=6)
        axes[0, i].axis("off")
        # Draw crop box on panel 0 and 3
        if i in (0, 3):
            y0, y1 = sl[0].start - (c - m_box), sl[0].stop - (c - m_box)
            x0, x1 = sl[1].start - (c - m_box), sl[1].stop - (c - m_box)
            rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#00e5ff", lw=1.3)
            axes[0, i].add_patch(rect)

        axes[1, i].imshow(im[sl])
        axes[1, i].set_title(f"Zoom {crop_sz}×{crop_sz} px ({crop_sz * PLATE_1X / 2 / 60:.1f}′)", fontsize=9, pad=4)
        axes[1, i].axis("off")

    fig.suptitle("Lunar Stacking Benchmark: Seestar S30 Pro (2026-12-25, 95.9% Waxing Gibbous, 30 mm f/5.3 APO)", fontsize=12.5)
    fig.savefig(os.path.join(OUT_DIR, "comparison_benchmark.png"), dpi=160)
    plt.close(fig)

    # 4. Qualitative B/R color-ratio map (scientific proxy, NOT quantitative FeO/TiO2!)
    r_f = np.where(flat_mask, flat_wb[0], np.nan)
    b_f = np.where(flat_mask, flat_wb[2], np.nan)
    br_ratio = b_f / np.maximum(r_f, 1e-3)
    # Normalize around median=1.0
    med_br = float(np.nanmedian(br_ratio))
    br_norm = br_ratio / med_br
    # Save B/R plot + histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]}, facecolor="#FFFFFF")
    c = br_norm.shape[0] // 2
    mb = 620
    im_br = ax1.imshow(br_norm[c - mb:c + mb, c - mb:c + mb], cmap="RdBu", vmin=0.88, vmax=1.12)
    ax1.set_title("Relative B/R Reflectance Ratio (Normalized, Median=1.0)\nBlue = higher B/R (Ti-rich mare proxy); Red = highlands/silicate")
    ax1.axis("off")
    cb = fig.colorbar(im_br, ax=ax1, fraction=0.042, pad=0.03)
    cb.set_label("Relative B / R (IRCUT visible bands only)")

    vals_br = br_norm[np.isfinite(br_norm) & (br_norm > 0.7) & (br_norm < 1.3)]
    ax2.hist(vals_br, bins=80, color="#4c72b0", edgecolor="white", lw=0.3, alpha=0.85)
    ax2.axvline(1.0, color="#111", ls="--", lw=1.0, label="Disk median (1.00)")
    ax2.set_xlabel("Relative B / R ratio")
    ax2.set_ylabel("Drizzled 2× pixel count")
    ax2.set_title(f"Color-Ratio Distribution (p05={np.percentile(vals_br,5):.3f}, p95={np.percentile(vals_br,95):.3f})")
    ax2.legend(frameon=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.suptitle("Qualitative Visible-Band Mineral Contrast — IRCUT Filter (No 750/950 nm; NOT wt% FeO/TiO2)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "mineral_br_ratio_map.png"), dpi=160)
    plt.close(fig)

    # 5. Split-half FRC resolution curve plot!
    fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor="#FFFFFF")
    styles = [
        ("raw002_top5_derot_2x", "RAW-002 Top 5% (derot, 2×)", "#9467bd", "-"),
        ("raw002_top15_derot_2x", "RAW-002 Top 15% (derot, 2×)", "#1f77b4", "-"),
        ("raw002_top30_derot_2x", "RAW-002 Top 30% (derot, 2×)", "#2ca02c", "-"),
        ("raw002_top50_derot_2x", "RAW-002 Top 50% (derot, 2×)", "#8c564b", "--"),
        ("raw002_top15_noderot_2x", "RAW-002 Top 15% (NO derot, 2×)", "#d62728", ":"),
        ("raw002_top15_map_2x", "RAW-002 Top 15% (MAP 7×7, 2×)", "#ff7f0e", "-."),
        ("all_top20_derot_2x", "ALL Top 20% (derot, 2×)", "#111111", "-"),
    ]
    for name, label, color, ls in styles:
        fp = os.path.join(STACK_DIR, f"frc_{name}.npz")
        if not os.path.exists(fp):
            continue
        z = np.load(fp)
        pix_arc = float(z["pix_arcsec"])
        # cycles per arcsec = freqs / (2 * pix_arc)
        cyc_arcsec = z["freqs"] / (2.0 * pix_arc)
        ax.plot(cyc_arcsec, z["frc"], color=color, ls=ls, lw=1.6, label=f"{label}  [cut={float(z['cut143']):.2f} Nyq]")
    ax.axhline(0.143, color="#666", ls="--", lw=1.0, label="FRC = 0.143 threshold")
    ax.axvline(1.0 / RAYLEIGH_ARCSEC, color="#b22222", ls=":", lw=1.2, label=f"Rayleigh 30mm (550nm): 1/{RAYLEIGH_ARCSEC:.2f}\"")
    ax.axvline(1.0 / (2.0 * PLATE_1X), color="#555", ls="-.", lw=0.9, label=f"1× Bayer-avg Nyquist: 1/{2*PLATE_1X:.2f}\"")
    ax.set_xlim(0.0, 0.27)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Spatial frequency (cycles / arcsec)")
    ax.set_ylabel("Split-half Fourier Ring Correlation (FRC)")
    ax.set_title("Unbiased Resolution Comparison (Independent Even/Odd Sub-Stacks, Unsharpened)")
    ax.legend(frameon=False, fontsize=8.0, loc="lower left")
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "frc_resolution_ablation.png"), dpi=160)
    plt.close(fig)

    # Copy analysis plots into OUT_DIR for neat packaging
    import shutil
    for fn in ["timeseries_diagnostics.png", "seeing_limb_sharpness.png"]:
        src = os.path.join(WORK, "analysis", fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT_DIR, fn))

    # Save final report JSON
    report = {
        "best_stack": best_name,
        "wb_gains": wb_gains,
        "rl_sigma_px": round(sigma_rl, 3),
        "rayleigh_limit_arcsec": round(RAYLEIGH_ARCSEC, 3),
        "plate_scale_1x_arcsec": round(PLATE_1X, 4),
        "plate_scale_2x_arcsec": round(PLATE_1X / 2.0, 4),
        "mineral_br_p05_p50_p95": [round(float(x), 4) for x in np.percentile(vals_br, [5, 50, 95])],
        "psf_limb_fwhm": psf_table,
        "stack_summary": stack_sum,
    }
    with open(os.path.join(OUT_DIR, "final_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nALL POSTPROCESSING & SCIENCE OUTPUTS SAVED TO:", OUT_DIR)


if __name__ == "__main__":
    main()
