import json
import os
import time
import numpy as np
import cupy as cp
from cupyx.scipy import ndimage as cp_ndi
from astropy.io import fits
from scipy.ndimage import gaussian_filter, shift as ndi_shift
import sys

sys.path.insert(0, r"d:\Radio Telescope\lunar_20261225")
from v3_local_ap_stack import (
    load_table, malvar_g_only_gpu, malvar_demosaic_gpu, make_global_bp, make_ap_bp,
    align_single_shift, stack_global_malvar_2x, warp_global_1x_gpu, warp_global_g_1x_gpu,
    batched_ap_shifts, build_ap_grid, check_fft_spike, measure_limb_psf_full, compute_frc,
    grad_ncc_shift, _KX_SOBEL, _KY_SOBEL, ROI_BIN, TABLE_CSV, V2_REPORT, ROI_SIZE, SCALE, OUT_SIZE, PLATE_2X,
)

OUT_DIR = r"D:\tmp\lunar_stack_20261225\stacks_v3b"
os.makedirs(OUT_DIR, exist_ok=True)


def interior_grad_score(g):
    # Brightness-invariant interior crater sharpness across 3 diverse regions (mild s=0.65 noise guard)
    patches = [
        ("NE", (slice(360, 620), slice(820, 1080))),
        ("Tycho", (slice(860, 1120), slice(480, 740))),
        ("Ctr", (slice(520, 780), slice(520, 780))),
    ]
    res = {}
    for nm, sl in patches:
        p = gaussian_filter(g[sl], 0.65)
        gr = np.hypot(*np.gradient(p))
        res[nm] = round(float(np.percentile(gr, 95) / max(p.std(), 1e-3)), 4)
    res["mean"] = round(float(np.mean(list(res.values()))), 4)
    return res


def score_frames_unbiased_ap(mm, tbl, cand_idx, shifts, rots, ys0, xs0, ap_sz, xs_1x, ys_1x):
    # Poisson-unbiased local sharpness: smooth slightly (sigma=0.65) to kill shot noise,
    # compute mean(Gx^2 + Gy^2), normalize ONLY by global frame transparency ratio (NOT local mean^2!).
    n_c = len(cand_idx)
    n_ap = len(ys0)
    q_mat = np.zeros((n_c, n_ap), dtype=np.float32)
    med_flux = float(np.median(tbl["disk_mean_g"][cand_idx]))
    y0g, x0g = cp.asarray(ys0), cp.asarray(xs0)
    y1g, x1g = y0g + ap_sz, x0g + ap_sz
    area = float(ap_sz * ap_sz)
    t0 = time.time()
    for k, gi in enumerate(cand_idx):
        g = malvar_g_only_gpu(mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi])
        ga = warp_global_g_1x_gpu(g, shifts[gi, 0], shifts[gi, 1], rots[gi], xs_1x, ys_1x)
        gs = cp_ndi.gaussian_filter(ga, 0.65)
        gx = cp_ndi.convolve(gs, _KX_SOBEL, mode="nearest")
        gy = cp_ndi.convolve(gs, _KY_SOBEL, mode="nearest")
        grad2 = gx * gx + gy * gy
        ig = cp.pad(grad2, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        sg = ig[y1g, x1g] - ig[y0g, x1g] - ig[y1g, x0g] + ig[y0g, x0g]
        flux_scale = max(float(tbl["disk_mean_g"][gi]) / med_flux, 0.7)
        # Divide by flux_scale^2 (pure global transparency compensation, zero dark-noise boost!)
        q_mat[k] = cp.asnumpy((sg / area) / (flux_scale * flux_scale))
    print(f"  [Q-unbiased AP={ap_sz}] {n_c} frames x {n_ap} APs in {time.time()-t0:.1f}s")
    return q_mat


# Exact cubic B-spline prefiltered AP warp (matches cp_ndi.map_coordinates order=3 MTF!)
_AP_SPLINE_KERNEL = cp.RawKernel(r'''
__device__ __forceinline__ float bspline3_w(float t, int idx) {
    float t2 = t * t;
    float t3 = t2 * t;
    if (idx == 0) return (1.0f - t) * (1.0f - t) * (1.0f - t) / 6.0f;
    if (idx == 1) return (3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f;
    if (idx == 2) return (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f;
    return t3 / 6.0f;
}

__device__ __forceinline__ float sample_bspline3(
    const float* coeff, int H, int W, int ch_off, float sy, float sx
) {
    int iy = (int)floorf(sy);
    int ix = (int)floorf(sx);
    float fy = sy - (float)iy;
    float fx = sx - (float)ix;
    float wy[4], wx[4];
    for (int k = 0; k < 4; ++k) {
        wy[k] = bspline3_w(fy, k);
        wx[k] = bspline3_w(fx, k);
    }
    float acc = 0.0f;
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0) yy = 0; else if (yy >= H) yy = H - 1;
        int row_off = ch_off + yy * W;
        float row_acc = 0.0f;
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0) xx = 0; else if (xx >= W) xx = W - 1;
            row_acc += coeff[row_off + xx] * wx[i + 1];
        }
        acc += row_acc * wy[j + 1];
    }
    return acc;
}

extern "C" __global__
void ap_bspline3_blend(
    const float* coeff, int H, int W,
    const int* ap_y0, const int* ap_x0,
    const float* ap_dy, const float* ap_dx,
    const float* ap_w, const float* win2d,
    int out_ap, int scale,
    float* num, float* den, int M
) {
    int out_W = W * scale, out_H = H * scale;
    int per = out_ap * out_ap;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)M * per) return;
    int m = (int)(tid / per);
    int rem = (int)(tid - (long long)m * per);
    int py = rem / out_ap, px = rem - py * out_ap;
    float w_win = win2d[rem] * ap_w[m];
    if (w_win <= 1e-8f) return;
    int oy = ap_y0[m] * scale + py;
    int ox = ap_x0[m] * scale + px;
    if (oy < 0 || oy >= out_H || ox < 0 || ox >= out_W) return;
    float sy = (float)ap_y0[m] + ((float)py + 0.5f) / (float)scale - 0.5f - ap_dy[m];
    float sx = (float)ap_x0[m] + ((float)px + 0.5f) / (float)scale - 0.5f - ap_dx[m];
    if (sy < 1.0f || sx < 1.0f || sy >= (float)(H - 2) || sx >= (float)(W - 2)) return;
    int hw = H * W, out_hw = out_H * out_W, oidx = oy * out_W + ox;
    atomicAdd(&den[oidx], w_win);
    for (int c = 0; c < 3; ++c) {
        atomicAdd(&num[c * out_hw + oidx], sample_bspline3(coeff, H, W, c * hw, sy, sx) * w_win);
    }
}
''', 'ap_bspline3_blend')


def run_bspline_ap_stack(
    name, mm, tbl, cand_idx, shifts, rots, ref_g_1x, q_mat, ys0, xs0, is_surf, ap_sz, k_keep, xs_1x, ys_1x
):
    t0 = time.time()
    n_c, n_ap = q_mat.shape
    frame_to_aps = {}
    for a in range(n_ap):
        top_loc = np.argsort(q_mat[:, a])[::-1][:k_keep]
        qv = q_mat[top_loc, a]
        q_med = max(float(np.median(qv)), 1e-9)
        ws = np.clip((qv / q_med) ** 2, 0.25, 4.0).astype(np.float32)
        for li, wi in zip(top_loc, ws):
            frame_to_aps.setdefault(int(li), []).append((a, float(wi)))

    win_ap, bp_ap = make_ap_bp(ap_sz)
    ref_fc_all = cp.stack([
        cp.conj(cp.fft.fft2((ref_g_1x[y0:y0 + ap_sz, x0:x0 + ap_sz] - cp.mean(ref_g_1x[y0:y0 + ap_sz, x0:x0 + ap_sz])) * win_ap) * bp_ap)
        for y0, x0 in zip(ys0, xs0)
    ], axis=0)
    out_ap = ap_sz * SCALE
    w1 = np.hanning(out_ap).astype(np.float32)
    win2d_gpu = cp.asarray(w1[:, None] * w1[None, :], dtype=cp.float32)
    num = cp.zeros((3, OUT_SIZE, OUT_SIZE), dtype=cp.float32)
    den = cp.zeros((OUT_SIZE, OUT_SIZE), dtype=cp.float32)
    ys0_all, xs0_all = cp.asarray(ys0, cp.int32), cp.asarray(xs0, cp.int32)
    py_off, px_off = cp.meshgrid(cp.arange(ap_sz, dtype=cp.int32), cp.arange(ap_sz, dtype=cp.int32), indexing="ij")

    active = sorted(frame_to_aps.keys())
    shift_mags = []
    for idx_f, loc_i in enumerate(active):
        gi = int(cand_idx[loc_i])
        lst = frame_to_aps[loc_i]
        ap_ids = np.array([x[0] for x in lst], dtype=np.int32)
        ap_ws = np.array([x[1] for x in lst], dtype=np.float32)
        M = len(ap_ids)

        rgb = malvar_demosaic_gpu(mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi])
        rgb_al = warp_global_1x_gpu(rgb, shifts[gi, 0], shifts[gi, 1], rots[gi], xs_1x, ys_1x)
        # Exact cubic B-spline prefilter on the 3 channels (matches order=3 MTF!)
        coeff = cp.empty_like(rgb_al)
        for ch in range(3):
            coeff[ch] = cp_ndi.spline_filter(rgb_al[ch], order=3, mode="nearest")

        ap_ids_g = cp.asarray(ap_ids, cp.int32)
        ay0, ax0 = ys0_all[ap_ids_g], xs0_all[ap_ids_g]
        mov = rgb_al[1][ay0[:, None, None] + py_off[None, :, :], ax0[:, None, None] + px_off[None, :, :]]
        pdx, pdy, pk = batched_ap_shifts(ref_fc_all[ap_ids_g], mov, win_ap, bp_ap)
        good = cp.asarray(is_surf[ap_ids]) & (pk > 0.14) & (cp.abs(pdx) <= 2.5) & (cp.abs(pdy) <= 2.5)
        pdx_c = cp.where(good, pdx, 0.0).astype(cp.float32)
        pdy_c = cp.where(good, pdy, 0.0).astype(cp.float32)
        if idx_f % 25 == 0 and int(cp.sum(good)) > 0:
            shift_mags.append(float(cp.mean(cp.hypot(pdx_c[good], pdy_c[good]))))

        tot = M * out_ap * out_ap
        _AP_SPLINE_KERNEL(
            ((tot + 255) // 256,), (256,),
            (coeff, np.int32(ROI_SIZE), np.int32(ROI_SIZE), ay0, ax0, pdy_c, pdx_c,
             cp.asarray(ap_ws, cp.float32), win2d_gpu, np.int32(out_ap), np.int32(SCALE), num, den, np.int32(M)),
        )

    out = cp.asnumpy(cp.where(den[None, :, :] > 1e-6, num / cp.maximum(den[None, :, :], 1e-6), 0.0))
    el = time.time() - t0
    msh = float(np.mean(shift_mags)) if shift_mags else 0.0
    print(f"  [{name}] touched={len(active)} k/AP={k_keep} mean_shift={msh:.3f}px | {el:.1f}s")
    return out, {"frames_touched": len(active), "k_per_ap": k_keep, "mean_local_shift_px": round(msh, 4), "elapsed_s": round(el, 1)}


def measure_true_rgb_dispersion_bilinear(mm, tbl, indices, shifts, rots):
    # Pure separate-channel bilinear stack (ZERO cross-channel Malvar leakage!) to measure true atmospheric dispersion!
    ys, xs = cp.meshgrid(cp.arange(OUT_SIZE, dtype=cp.float32), cp.arange(OUT_SIZE, dtype=cp.float32), indexing="ij")
    c_in = np.float32(ROI_SIZE * 0.5)
    acc = cp.zeros((3, OUT_SIZE, OUT_SIZE), dtype=cp.float32)
    for gi in indices[:250]:
        a = cp.asarray(mm[gi], dtype=cp.float32)
        g1 = a[0::2, 0::2] - np.float32(tbl["bg_g1"][gi])
        r  = a[0::2, 1::2] - np.float32(tbl["bg_r"][gi])
        b  = a[1::2, 0::2] - np.float32(tbl["bg_b"][gi])
        g2 = a[1::2, 1::2] - np.float32(tbl["bg_g2"][gi])
        dx, dy = np.float32(shifts[gi, 0]), np.float32(shifts[gi, 1])
        rad = np.radians(float(rots[gi]))
        co, si = np.float32(np.cos(rad)), np.float32(np.sin(rad))
        xrel = (xs + 0.5) / SCALE - 0.5 - c_in - dx
        yrel = (ys + 0.5) / SCALE - 0.5 - c_in - dy
        sx = co * xrel - si * yrel + c_in
        sy = si * xrel + co * yrel + c_in
        # Sample each sub-lattice in its exact half-res coordinate frame!
        # G1 at (2j, 2i) -> (j, i) = (sy/2, sx/2)
        # R  at (2j, 2i+1) -> (sy/2, (sx-1)/2)
        # B  at (2j+1, 2i) -> ((sy-1)/2, sx/2)
        # G2 at (2j+1, 2i+1) -> ((sy-1)/2, (sx-1)/2)
        acc[0] += cp_ndi.map_coordinates(r,  cp.stack([sy * 0.5, (sx - 1.0) * 0.5]), order=3, mode="constant", cval=0.0)
        acc[1] += 0.5 * (
            cp_ndi.map_coordinates(g1, cp.stack([sy * 0.5, sx * 0.5]), order=3, mode="constant", cval=0.0)
            + cp_ndi.map_coordinates(g2, cp.stack([(sy - 1.0) * 0.5, (sx - 1.0) * 0.5]), order=3, mode="constant", cval=0.0)
        )
        acc[2] += cp_ndi.map_coordinates(b,  cp.stack([(sy - 1.0) * 0.5, sx * 0.5]), order=3, mode="constant", cval=0.0)
    rgb = cp.asnumpy(acc / min(250, len(indices)))
    # Measure shift on central craters AND 4 quadrants using sigma=1.2 gradient NCC!
    sl_c = (slice(360, 1040), slice(360, 1040))
    rx, ry = grad_ncc_shift(rgb[1][sl_c], rgb[0][sl_c])
    bx, by = grad_ncc_shift(rgb[1][sl_c], rgb[2][sl_c])
    quads = {}
    for qn, sl in [("NW", (slice(280, 680), slice(280, 680))), ("NE", (slice(280, 680), slice(720, 1120))),
                   ("SW", (slice(720, 1120), slice(280, 680))), ("SE", (slice(720, 1120), slice(720, 1120)))]:
        qx, qy = grad_ncc_shift(rgb[1][sl], rgb[0][sl])
        px, py = grad_ncc_shift(rgb[1][sl], rgb[2][sl])
        quads[qn] = {"R-G": [round(qx, 3), round(qy, 3)], "B-G": [round(px, 3), round(py, 3)]}
    return {"R-G_center_2x": [round(rx, 4), round(ry, 4)], "B-G_center_2x": [round(bx, 4), round(by, 4)], "quads": quads}


def save_fits(name, arr, meta=None):
    hdu = fits.PrimaryHDU(arr.astype(np.float32))
    hdu.header["TELESCOP"] = "ZWO Seestar S30 Pro"
    hdu.header["PIXSCALE"] = round(PLATE_2X, 5)
    if meta:
        for k, v in meta.items():
            hdu.header[k] = v
    hdu.writeto(os.path.join(OUT_DIR, name), overwrite=True)


def main():
    t0 = time.time()
    tbl = load_table(TABLE_CSV)
    with open(V2_REPORT) as f:
        v2r = json.load(f)
    sa = float(v2r["rotation_calibration"]["fit_slope_a"])
    ib = float(v2r["rotation_calibration"]["fit_intercept_b_deg"])
    n_tot = len(tbl["global_idx"])
    mm = np.memmap(ROI_BIN, dtype=np.uint8, mode="r", shape=(n_tot, ROI_SIZE, ROI_SIZE))

    v2_good = np.where((tbl["video_id"] == 2) & (tbl["good_trans"] > 0.5))[0]
    ref_idx = int(v2_good[np.argmax(tbl["q_score"][v2_good])])
    q_ref = float(tbl["q_deg"][ref_idx])

    # Align ALL RAW-002 good-transparency frames with Malvar G + calibrated V2 rotation
    win_g, bp_g = make_global_bp(ROI_SIZE)
    ref_g = malvar_g_only_gpu(mm[ref_idx], tbl["bg_g1"][ref_idx], tbl["bg_r"][ref_idx], tbl["bg_b"][ref_idx], tbl["bg_g2"][ref_idx])
    ref_fc = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win_g) * bp_g)

    shifts = np.zeros((n_tot, 2), dtype=np.float32)
    rots = np.zeros(n_tot, dtype=np.float32)
    peaks = np.zeros(n_tot, dtype=np.float32)
    ta = time.time()
    for gi in v2_good:
        ang = float(sa * (tbl["q_deg"][gi] - q_ref) + ib)
        rots[gi] = ang
        g = malvar_g_only_gpu(mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi])
        gr = cp_ndi.rotate(g, ang, reshape=False, order=1, mode="constant", cval=0.0) if abs(ang) > 1e-4 else g
        dx, dy, pk = align_single_shift(ref_fc, gr, win_g, bp_g)
        shifts[gi] = [dx, dy]
        peaks[gi] = pk
    v2_ok = v2_good[(peaks[v2_good] > 0.08) & (np.abs(shifts[v2_good, 0]) < 50.0) & (np.abs(shifts[v2_good, 1]) < 50.0)]
    v2_by_q = v2_ok[np.argsort(tbl["q_score"][v2_ok])[::-1]]
    print(f"[V3b] RAW-002 Malvar aligned: {len(v2_ok)}/{len(v2_good)} in {time.time()-ta:.1f}s")

    # 1. Measure TRUE pure-Bayer R-G / B-G atmospheric dispersion (zero Malvar leakage!)
    disp = measure_true_rgb_dispersion_bilinear(mm, tbl, v2_by_q, shifts, rots)
    print("[V3b] TRUE separate-channel dispersion:", disp)

    # 2. Global Malvar+B-spline ablation: top 5%, 10%, 15%, 25% of RAW-002
    report = {"dispersion_pure_bayer": disp, "global_ablation": {}, "local_ap_ablation": {}}
    best_score = -1.0
    best_name, best_arr = None, None
    for pct, label in [(0.05, "g_t05"), (0.10, "g_t10"), (0.15, "g_t15"), (0.25, "g_t25")]:
        idxs = v2_by_q[:int(pct * len(v2_by_q))]
        ws = (np.clip(tbl["q_score"][idxs], 0.05, 1.0) ** 2).astype(np.float32)
        arr = cp.asnumpy(stack_global_malvar_2x(mm, tbl, idxs, shifts, rots, ws))
        psf = measure_limb_psf_full(arr[1], PLATE_2X)
        ig = interior_grad_score(arr[1])
        fft_c = check_fft_spike(arr[1])
        save_fits(f"{label}_2x.fits", arr, {"NFRAMES": len(idxs), "PCT": pct})
        report["global_ablation"][label] = {"n": int(len(idxs)), "psf": psf, "interior_grad": ig, "fft": fft_c}
        print(f"  [{label}] N={len(idxs):4d} | ESF={psf['esf_10_90_fwhm_arcsec']:.2f}\" Moff={psf['moffat_fwhm_arcsec']:.2f}\" | ig_mean={ig['mean']:.4f} ({ig['NE']}/{ig['Tycho']}/{ig['Ctr']}) | disk_05={fft_c['disk_05_05_ratio']:.2f}x")
        if label == "g_t15":
            g15_arr = arr

    # 3. Poisson-unbiased Local-AP with EXACT cubic B-spline prefilter on top 3,500 RAW-002 frames!
    cand = np.sort(v2_by_q[:3500])
    ref_2x_g = cp.asarray(g15_arr[1], dtype=cp.float32)
    ref_g_1x = 0.25 * (ref_2x_g[0::2, 0::2] + ref_2x_g[0::2, 1::2] + ref_2x_g[1::2, 0::2] + ref_2x_g[1::2, 1::2])
    ys_1x, xs_1x = cp.meshgrid(cp.arange(ROI_SIZE, dtype=cp.float32), cp.arange(ROI_SIZE, dtype=cp.float32), indexing="ij")

    for ap_sz, stride, k_list in [(64, 32, [350, 700]), (48, 24, [350, 700])]:
        ys0, xs0, is_surf = build_ap_grid(ref_g_1x, ap_sz, stride, min_max_val=8.0)
        q_mat = score_frames_unbiased_ap(mm, tbl, cand, shifts, rots, ys0, xs0, ap_sz, xs_1x, ys_1x)
        for k_keep in k_list:
            nm = f"ap{ap_sz}_k{k_keep}"
            arr, meta = run_bspline_ap_stack(nm, mm, tbl, cand, shifts, rots, ref_g_1x, q_mat, ys0, xs0, is_surf, ap_sz, k_keep, xs_1x, ys_1x)
            psf = measure_limb_psf_full(arr[1], PLATE_2X)
            ig = interior_grad_score(arr[1])
            fft_c = check_fft_spike(arr[1])
            save_fits(f"{nm}_2x.fits", arr, {"AP": ap_sz, "KKEEP": k_keep})
            report["local_ap_ablation"][nm] = {"meta": meta, "psf": psf, "interior_grad": ig, "fft": fft_c}
            print(f"  [{nm}] ESF={psf['esf_10_90_fwhm_arcsec']:.2f}\" Moff={psf['moffat_fwhm_arcsec']:.2f}\" | ig_mean={ig['mean']:.4f} ({ig['NE']}/{ig['Tycho']}/{ig['Ctr']}) | disk_05={fft_c['disk_05_05_ratio']:.2f}x")

    # 4. Select overall winner maximizing interior crater gradient (tie-break: lowest Moffat FWHM)
    all_entries = {}
    for k, v in report["global_ablation"].items():
        all_entries[k] = v
    for k, v in report["local_ap_ablation"].items():
        all_entries[k] = v
    winner = max(all_entries.keys(), key=lambda k: (all_entries[k]["interior_grad"]["mean"], -all_entries[k]["psf"]["moffat_fwhm_arcsec"]))
    print(f"\n[V3b] WINNER: {winner} -> {all_entries[winner]['interior_grad']} | ESF={all_entries[winner]['psf']['esf_10_90_fwhm_arcsec']}\" | Moff={all_entries[winner]['psf']['moffat_fwhm_arcsec']}\"")
    report["winner"] = winner

    # Also compute gold-standard split-half FRC on the GLOBAL g_t15 (unbiased baseline!) AND g_t10
    win_arr = fits.getdata(os.path.join(OUT_DIR, f"{winner}_2x.fits")).astype(np.float32)
    # Apply pure-Bayer atmospheric dispersion shift to R and B relative to G (subtract sky pedestal too)
    rx, ry = disp["R-G_center_2x"]
    bx, by = disp["B-G_center_2x"]
    disp_arr = win_arr.copy()
    disp_arr[0] = ndi_shift(win_arr[0], (-ry, -rx), order=3, mode="constant", cval=0.0)
    disp_arr[2] = ndi_shift(win_arr[2], (-by, -bx), order=3, mode="constant", cval=0.0)
    # Zero background using outer disk ring (r > 580 px from center, guaranteed free of AP mask zeros!)
    g = disp_arr[1]
    ys_d, xs_d = np.where(g > 20.0)
    cy, cx = float(ys_d.mean()), float(xs_d.mean())
    yy, xx = np.ogrid[:OUT_SIZE, :OUT_SIZE]
    rr = np.hypot(yy - cy, xx - cx)
    sky_ring = (rr > 590) & (rr < 660) & (g > 0.01)
    bg_vals = {}
    for ch, cn in [(0, "R"), (1, "G"), (2, "B")]:
        bval = float(np.median(disp_arr[ch][sky_ring])) if sky_ring.sum() > 500 else 0.0
        disp_arr[ch] = np.clip(disp_arr[ch] - bval, 0.0, None)
        bg_vals[cn] = round(bval, 4)
    report["sky_ring_bg_subtracted"] = bg_vals
    save_fits("v3b_winner_clean_2x.fits", disp_arr, {"SOURCE": winner})

    # Compute independent even/odd split-half FRC on g_t15 (pure unbiased curve for final report!)
    g15_idx = v2_by_q[:int(0.15 * len(v2_by_q))]
    g15_ws = (np.clip(tbl["q_score"][g15_idx], 0.05, 1.0) ** 2).astype(np.float32)
    ha = cp.asnumpy(stack_global_malvar_2x(mm, tbl, g15_idx[0::2], shifts, rots, g15_ws[0::2]))
    hb = cp.asnumpy(stack_global_malvar_2x(mm, tbl, g15_idx[1::2], shifts, rots, g15_ws[1::2]))
    c = OUT_SIZE // 2
    hw = 520
    freqs, frc, c143, c05 = compute_frc(ha[1, c - hw:c + hw, c - hw:c + hw], hb[1, c - hw:c + hw, c - hw:c + hw])
    np.savez(os.path.join(OUT_DIR, "frc_v3b_g_t15.npz"), freqs=freqs, frc=frc, cut143=c143, cut05=c05, pix_arcsec=PLATE_2X)
    report["unbiased_frc_g_t15"] = {
        "frc_050": round(float(frc[int(round(0.50 * (len(freqs) - 1)))]), 4),
        "frc_070": round(float(frc[int(round(0.70 * (len(freqs) - 1)))]), 4),
        "frc_080": round(float(frc[int(round(0.80 * (len(freqs) - 1)))]), 4),
        "frc_090": round(float(frc[int(round(0.90 * (len(freqs) - 1)))]), 4),
        "frc_095": round(float(frc[int(round(0.95 * (len(freqs) - 1)))]), 4),
        "cut_0143_nyq": round(c143, 4),
        "cut_05_nyq": round(c05, 4),
        "disk_snr": round(float((0.5 * (ha[1, 500:700, 500:700] + hb[1, 500:700, 500:700])).std() / max((ha[1, 500:700, 500:700] - hb[1, 500:700, 500:700]).std() / 2.0, 1e-6)), 1),
    }

    report["total_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT_DIR, "v3b_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nDONE V3b in {report['total_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
