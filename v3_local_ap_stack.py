import json
import os
import time
import numpy as np
import cupy as cp
from cupyx.scipy import ndimage as cp_ndi
from astropy.io import fits
from scipy.ndimage import map_coordinates, gaussian_filter, shift as ndi_shift
from scipy.optimize import curve_fit

WORK = r"D:\tmp\lunar_stack_20261225"
ROI_BIN = os.path.join(WORK, "analysis", "rois_raw8.bin")
TABLE_CSV = os.path.join(WORK, "analysis", "frame_table.csv")
V2_REPORT = r"d:\Radio Telescope\lunar_20261225\outputs\v2\v2_report.json"
OUT_STACK_DIR = os.path.join(WORK, "stacks_v3")
os.makedirs(OUT_STACK_DIR, exist_ok=True)

ROI_SIZE = 704
SCALE = 2
OUT_SIZE = ROI_SIZE * SCALE  # 1408
PLATE_1X = 206265.0 * 2.9e-3 / 160.0  # 3.73855 arcsec/px
PLATE_2X = PLATE_1X / SCALE           # 1.86927 arcsec/px


def load_table(path):
    with open(path, "r", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    arr = np.array(rows, dtype=np.float64)
    return {k: arr[:, i] for i, k in enumerate(hdr)}


# Precomputed Malvar-He-Cutler (2004) 5x5 GRBG linear demosaic kernels (kills 0.707 Nyq Bayer moire!)
_K_G = cp.array(
    [[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]],
    dtype=cp.float32,
) / 8.0
_K_RB_H = cp.array(
    [[0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, 0.5, 0, 0]],
    dtype=cp.float32,
) / 8.0
_K_RB_V = _K_RB_H.T.copy()
_K_RB_D = cp.array(
    [[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]],
    dtype=cp.float32,
) / 8.0

_KX_SOBEL = cp.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=cp.float32) / 8.0
_KY_SOBEL = _KX_SOBEL.T.copy()

# Fused CUDA kernel: batched Catmull-Rom bicubic patch warp + Hann^2 overlap-add into 2x canvas.
# Avoids Python loop overhead over hundreds of APs per frame!
_AP_BLEND_KERNEL = cp.RawKernel(r'''
__device__ __forceinline__ float catmull_rom(float p0, float p1, float p2, float p3, float t) {
    float a0 = -0.5f*p0 + 1.5f*p1 - 1.5f*p2 + 0.5f*p3;
    float a1 = p0 - 2.5f*p1 + 2.0f*p2 - 0.5f*p3;
    float a2 = -0.5f*p0 + 0.5f*p2;
    float a3 = p1;
    return ((a0*t + a1)*t + a2)*t + a3;
}

__device__ __forceinline__ float sample_bicubic(
    const float* img, int H, int W, int ch_off, float sy, float sx
) {
    int iy = (int)floorf(sy);
    int ix = (int)floorf(sx);
    float fy = sy - (float)iy;
    float fx = sx - (float)ix;
    float rows[4];
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0) yy = 0; else if (yy >= H) yy = H - 1;
        int row_off = ch_off + yy * W;
        float vals[4];
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0) xx = 0; else if (xx >= W) xx = W - 1;
            vals[i + 1] = img[row_off + xx];
        }
        rows[j + 1] = catmull_rom(vals[0], vals[1], vals[2], vals[3], fx);
    }
    return catmull_rom(rows[0], rows[1], rows[2], rows[3], fy);
}

extern "C" __global__
void ap_bicubic_blend_kernel(
    const float* rgb,         // (3, H, W) globally aligned 1x image
    int H, int W,
    const int* ap_y0,         // (M,) AP top-left y in 1x coords
    const int* ap_x0,         // (M,) AP top-left x in 1x coords
    const float* ap_dy,       // (M,) local shift dy (ref - mov) in 1x coords
    const float* ap_dx,       // (M,) local shift dx (ref - mov) in 1x coords
    const float* ap_w,        // (M,) frame quality weight for this AP
    const float* win2d,       // (out_ap, out_ap) 2D Hann^2 weight
    int out_ap,               // ap_sz * scale
    int scale,
    float* num,               // (3, H*scale, W*scale)
    float* den,               // (H*scale, W*scale)
    int M
) {
    int out_W = W * scale;
    int out_H = H * scale;
    int total_per_ap = out_ap * out_ap;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * total_per_ap;
    if (tid >= total) return;

    int m = (int)(tid / total_per_ap);
    int rem = (int)(tid - (long long)m * total_per_ap);
    int py = rem / out_ap;
    int px = rem - py * out_ap;

    float w_win = win2d[rem] * ap_w[m];
    if (w_win <= 1e-8f) return;

    int oy = ap_y0[m] * scale + py;
    int ox = ap_x0[m] * scale + px;
    if (oy < 0 || oy >= out_H || ox < 0 || ox >= out_W) return;

    // Exact inverse coordinate matching pixel centers: out pixel (py+0.5)/scale - 0.5
    float sy = (float)ap_y0[m] + ((float)py + 0.5f) / (float)scale - 0.5f - ap_dy[m];
    float sx = (float)ap_x0[m] + ((float)px + 0.5f) / (float)scale - 0.5f - ap_dx[m];
    if (sy < 1.0f || sx < 1.0f || sy >= (float)(H - 2) || sx >= (float)(W - 2)) return;

    int hw = H * W;
    int out_hw = out_H * out_W;
    int oidx = oy * out_W + ox;
    atomicAdd(&den[oidx], w_win);
    for (int c = 0; c < 3; ++c) {
        float v = sample_bicubic(rgb, H, W, c * hw, sy, sx);
        atomicAdd(&num[c * out_hw + oidx], v * w_win);
    }
}
''', 'ap_bicubic_blend_kernel')


def malvar_demosaic_gpu(raw_u8, bg_g1, bg_r, bg_b, bg_g2):
    v = cp.asarray(raw_u8, dtype=cp.float32)
    v[0::2, 0::2] -= np.float32(bg_g1)
    v[0::2, 1::2] -= np.float32(bg_r)
    v[1::2, 0::2] -= np.float32(bg_b)
    v[1::2, 1::2] -= np.float32(bg_g2)
    g_at_rb = cp_ndi.convolve(v, _K_G, mode="nearest")
    rb_h = cp_ndi.convolve(v, _K_RB_H, mode="nearest")
    rb_v = cp_ndi.convolve(v, _K_RB_V, mode="nearest")
    rb_d = cp_ndi.convolve(v, _K_RB_D, mode="nearest")
    g = v.copy()
    g[0::2, 1::2] = g_at_rb[0::2, 1::2]
    g[1::2, 0::2] = g_at_rb[1::2, 0::2]
    r = v.copy()
    r[0::2, 0::2] = rb_h[0::2, 0::2]
    r[1::2, 1::2] = rb_v[1::2, 1::2]
    r[1::2, 0::2] = rb_d[1::2, 0::2]
    b = v.copy()
    b[0::2, 0::2] = rb_v[0::2, 0::2]
    b[1::2, 1::2] = rb_h[1::2, 1::2]
    b[0::2, 1::2] = rb_d[0::2, 1::2]
    return cp.stack([r, g, b], axis=0)


def malvar_g_only_gpu(raw_u8, bg_g1, bg_r, bg_b, bg_g2):
    v = cp.asarray(raw_u8, dtype=cp.float32)
    v[0::2, 0::2] -= np.float32(bg_g1)
    v[0::2, 1::2] -= np.float32(bg_r)
    v[1::2, 0::2] -= np.float32(bg_b)
    v[1::2, 1::2] -= np.float32(bg_g2)
    g_at_rb = cp_ndi.convolve(v, _K_G, mode="nearest")
    g = v.copy()
    g[0::2, 1::2] = g_at_rb[0::2, 1::2]
    g[1::2, 0::2] = g_at_rb[1::2, 0::2]
    return g


def make_global_bp(size):
    w = cp.hanning(size).astype(cp.float32)
    win = w[:, None] * w[None, :]
    yy, xx = cp.meshgrid(cp.fft.fftfreq(size), cp.fft.fftfreq(size), indexing="ij")
    rr = cp.sqrt(xx * xx + yy * yy)
    bp = cp.exp(-0.5 * (rr / 0.25) ** 2) * (1.0 - cp.exp(-0.5 * (rr / 0.015) ** 2))
    return win, bp.astype(cp.float32)


def make_ap_bp(ap_sz):
    w = cp.hanning(ap_sz).astype(cp.float32)
    win = w[:, None] * w[None, :]
    yy, xx = cp.meshgrid(cp.fft.fftfreq(ap_sz), cp.fft.fftfreq(ap_sz), indexing="ij")
    rr = cp.sqrt(xx * xx + yy * yy)
    # Regularized bandpass: keeps crisp crater edges, kills DC & pixel noise
    bp = cp.exp(-0.5 * (rr / 0.28) ** 2) * (1.0 - cp.exp(-0.5 * (rr / 0.03) ** 2))
    return win, bp.astype(cp.float32)


def align_single_shift(ref_fc, img, win, bp):
    f = cp.fft.fft2((img - cp.mean(img)) * win) * bp
    r = ref_fc * f
    # Soft-whitened phase correlation (stable against low-contrast patches!)
    amp = cp.abs(r)
    r /= (amp + 0.05 * cp.mean(amp) + 1e-6)
    cc = cp.fft.ifft2(r).real
    h, w = cc.shape
    idx = int(cp.argmax(cc))
    iy, ix = divmod(idx, w)
    c0 = float(cc[iy, ix])
    dym, dyp = float(cc[(iy - 1) % h, ix]), float(cc[(iy + 1) % h, ix])
    dxm, dxp = float(cc[iy, (ix - 1) % w]), float(cc[iy, (ix + 1) % w])
    dy_s = float(np.clip(0.5 * (dym - dyp) / (dym - 2.0 * c0 + dyp + 1e-8), -0.5, 0.5))
    dx_s = float(np.clip(0.5 * (dxm - dxp) / (dxm - 2.0 * c0 + dxp + 1e-8), -0.5, 0.5))
    if iy > h // 2:
        iy -= h
    if ix > w // 2:
        ix -= w
    return -float(ix + dx_s), -float(iy + dy_s), c0


def warp_global_1x_gpu(rgb, dx, dy, ang_deg, xs_1x, ys_1x):
    rad = np.radians(float(ang_deg))
    co, si = np.float32(np.cos(rad)), np.float32(np.sin(rad))
    c = np.float32(ROI_SIZE * 0.5)
    xrel = (xs_1x - c) - np.float32(dx)
    yrel = (ys_1x - c) - np.float32(dy)
    sx = co * xrel - si * yrel + c
    sy = si * xrel + co * yrel + c
    coords = cp.stack([sy, sx])
    out = cp.empty_like(rgb)
    for ch in range(3):
        out[ch] = cp_ndi.map_coordinates(rgb[ch], coords, order=3, mode="constant", cval=0.0)
    return out


def warp_global_g_1x_gpu(g, dx, dy, ang_deg, xs_1x, ys_1x):
    rad = np.radians(float(ang_deg))
    co, si = np.float32(np.cos(rad)), np.float32(np.sin(rad))
    c = np.float32(ROI_SIZE * 0.5)
    xrel = (xs_1x - c) - np.float32(dx)
    yrel = (ys_1x - c) - np.float32(dy)
    sx = co * xrel - si * yrel + c
    sy = si * xrel + co * yrel + c
    return cp_ndi.map_coordinates(g, cp.stack([sy, sx]), order=1, mode="constant", cval=0.0)


def stack_global_malvar_2x(mm, tbl, indices, shifts, rots, weights):
    ys, xs = cp.meshgrid(
        cp.arange(OUT_SIZE, dtype=cp.float32),
        cp.arange(OUT_SIZE, dtype=cp.float32),
        indexing="ij",
    )
    c_in = np.float32(ROI_SIZE * 0.5)
    c_out = np.float32(OUT_SIZE * 0.5)
    acc = cp.zeros((3, OUT_SIZE, OUT_SIZE), dtype=cp.float32)
    wsum = np.float32(0.0)
    for k, gi in enumerate(indices):
        rgb = malvar_demosaic_gpu(
            mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi]
        )
        dx, dy = np.float32(shifts[gi, 0]), np.float32(shifts[gi, 1])
        rad = np.radians(float(rots[gi]))
        co, si = np.float32(np.cos(rad)), np.float32(np.sin(rad))
        # Exact center-matched inverse coordinate mapping
        xrel = (xs + 0.5) / SCALE - 0.5 - c_in - dx
        yrel = (ys + 0.5) / SCALE - 0.5 - c_in - dy
        sx = co * xrel - si * yrel + c_in
        sy = si * xrel + co * yrel + c_in
        coords = cp.stack([sy, sx])
        fw = np.float32(weights[k])
        for ch in range(3):
            acc[ch] += cp_ndi.map_coordinates(rgb[ch], coords, order=3, mode="constant", cval=0.0) * fw
        wsum += fw
    return acc / max(float(wsum), 1e-6)


def batched_ap_shifts(ref_fc_batch, mov_batch, win_ap, bp_ap):
    # mov_batch: (M, ap, ap) float32 on GPU
    means = cp.mean(mov_batch, axis=(1, 2), keepdims=True)
    f = cp.fft.fft2((mov_batch - means) * win_ap[None, :, :]) * bp_ap[None, :, :]
    # Regularized cross-correlation (normalized to zero-mean energy -> smooth, zero grid spike bias!)
    r = ref_fc_batch * f
    cc = cp.fft.ifft2(r).real
    # Normalize correlation by RMS energy for peak QC threshold
    e_mov = cp.sqrt(cp.sum(cp.abs(f) ** 2, axis=(1, 2)) + 1e-6)
    e_ref = cp.sqrt(cp.sum(cp.abs(ref_fc_batch) ** 2, axis=(1, 2)) + 1e-6)
    cc_n = cc * (mov_batch.shape[1] * mov_batch.shape[2]) / (e_mov * e_ref + 1e-6)[:, None, None]

    M, H, W = cc_n.shape
    flat = cc_n.reshape(M, -1)
    idx = cp.argmax(flat, axis=1)
    iy = idx // W
    ix = idx % W
    m_ar = cp.arange(M)
    c0 = cc_n[m_ar, iy, ix]
    dym = cc_n[m_ar, (iy - 1) % H, ix]
    dyp = cc_n[m_ar, (iy + 1) % H, ix]
    dxm = cc_n[m_ar, iy, (ix - 1) % W]
    dxp = cc_n[m_ar, iy, (ix + 1) % W]
    dy_s = cp.clip(0.5 * (dym - dyp) / (dym - 2.0 * c0 + dyp + 1e-8), -0.5, 0.5)
    dx_s = cp.clip(0.5 * (dxm - dxp) / (dxm - 2.0 * c0 + dxp + 1e-8), -0.5, 0.5)
    iy_f = cp.where(iy > H // 2, iy - H, iy).astype(cp.float32) + dy_s
    ix_f = cp.where(ix > W // 2, ix - W, ix).astype(cp.float32) + dx_s
    # Return shift (dx, dy) such that mov(x - dx, y - dy) matches ref(x, y)
    return -ix_f, -iy_f, c0


def build_ap_grid(ref_g_1x, ap_sz, stride, min_max_val=10.0):
    ys0, xs0 = [], []
    is_surface = []
    for y0 in range(0, ROI_SIZE - ap_sz + 1, stride):
        for x0 in range(0, ROI_SIZE - ap_sz + 1, stride):
            patch = ref_g_1x[y0:y0 + ap_sz, x0:x0 + ap_sz]
            p_max = float(cp.max(patch))
            if p_max >= min_max_val:
                ys0.append(y0)
                xs0.append(x0)
                # Track contrast richness (avoid pure empty-sky margin APs shifting on noise!)
                p_std = float(cp.std(patch))
                is_surface.append(p_std >= 2.5 and float(cp.mean(patch > 8.0)) >= 0.08)
    return np.array(ys0, dtype=np.int32), np.array(xs0, dtype=np.int32), np.array(is_surface, dtype=bool)


def score_frames_per_ap(mm, tbl, cand_idx, shifts, rots, ys0, xs0, ap_sz, xs_1x, ys_1x):
    n_c = len(cand_idx)
    n_ap = len(ys0)
    q_mat = np.zeros((n_c, n_ap), dtype=np.float32)
    t0 = time.time()
    for k, gi in enumerate(cand_idx):
        g = malvar_g_only_gpu(
            mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi]
        )
        ga = warp_global_g_1x_gpu(g, shifts[gi, 0], shifts[gi, 1], rots[gi], xs_1x, ys_1x)
        gx = cp_ndi.convolve(ga, _KX_SOBEL, mode="nearest")
        gy = cp_ndi.convolve(ga, _KY_SOBEL, mode="nearest")
        grad2 = gx * gx + gy * gy
        # Compute local Tenengrad normalized by (local mean intensity)^2 per AP (haze-invariant!)
        # Build integral images for O(1) arbitrary AP box sums!
        ig = cp.pad(grad2, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        im = cp.pad(cp.maximum(ga, 0.0), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        y0g = cp.asarray(ys0)
        x0g = cp.asarray(xs0)
        y1g = y0g + ap_sz
        x1g = x0g + ap_sz
        sg = ig[y1g, x1g] - ig[y0g, x1g] - ig[y1g, x0g] + ig[y0g, x0g]
        sm = im[y1g, x1g] - im[y0g, x1g] - im[y1g, x0g] + im[y0g, x0g]
        area = float(ap_sz * ap_sz)
        mg = sg / area
        mm_val = cp.maximum(sm / area, 5.0)
        q_mat[k] = cp.asnumpy(mg / (mm_val * mm_val))
        if (k + 1) % 2000 == 0:
            print(f"    [Q-AP {ap_sz}] scored {k+1}/{n_c} ({time.time()-t0:.1f}s)")
    print(f"    [Q-AP {ap_sz}] done {n_c} frames x {n_ap} APs in {time.time()-t0:.1f}s")
    return q_mat


def run_local_ap_stack(
    name, mm, tbl, cand_idx, shifts, rots, ref_g_1x, q_mat, ys0, xs0, is_surf, ap_sz, top_frac,
    win_ap, bp_ap, ref_fc_all, win2d_gpu, xs_1x, ys_1x, parity_filter=None, max_shift_px=2.8
):
    t0 = time.time()
    n_c, n_ap = q_mat.shape
    k_keep = max(40, int(round(top_frac * n_c)))
    if parity_filter is not None:
        # Even/odd frame split for unbiased split-half FRC!
        mask_p = (np.arange(n_c) % 2) == parity_filter
    else:
        mask_p = np.ones(n_c, dtype=bool)

    # Build inverted map: frame local index -> list of (ap_idx, weight)
    frame_to_aps = {}
    for a in range(n_ap):
        qa = q_mat[:, a].copy()
        qa[~mask_p] = -1.0
        top_local = np.argsort(qa)[::-1][:k_keep]
        if parity_filter is not None:
            top_local = top_local[:max(20, k_keep // 2)]
        q_vals = qa[top_local]
        # Normalize weights relative to median of selected AP frames -> exponent 2.0 favors sharpest moments
        q_med = max(float(np.median(q_vals)), 1e-9)
        ws = np.clip((q_vals / q_med) ** 2, 0.25, 4.0).astype(np.float32)
        for loc_i, w_i in zip(top_local, ws):
            frame_to_aps.setdefault(int(loc_i), []).append((a, float(w_i)))

    out_ap = ap_sz * SCALE
    num = cp.zeros((3, OUT_SIZE, OUT_SIZE), dtype=cp.float32)
    den = cp.zeros((OUT_SIZE, OUT_SIZE), dtype=cp.float32)
    ys0_all = cp.asarray(ys0, dtype=cp.int32)
    xs0_all = cp.asarray(xs0, dtype=cp.int32)

    # Track alignment QC stats
    n_pairs = 0
    n_shifted = 0
    shift_mags = []
    # Precompute pixel coordinates inside patch for fast vectorized gather
    py_off, px_off = cp.meshgrid(
        cp.arange(ap_sz, dtype=cp.int32), cp.arange(ap_sz, dtype=cp.int32), indexing="ij"
    )

    active_frames = sorted(frame_to_aps.keys())
    for idx_f, loc_i in enumerate(active_frames):
        gi = int(cand_idx[loc_i])
        ap_list = frame_to_aps[loc_i]
        ap_ids = np.array([x[0] for x in ap_list], dtype=np.int32)
        ap_ws = np.array([x[1] for x in ap_list], dtype=np.float32)
        M = len(ap_ids)

        rgb = malvar_demosaic_gpu(
            mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi]
        )
        rgb_al = warp_global_1x_gpu(rgb, shifts[gi, 0], shifts[gi, 1], rots[gi], xs_1x, ys_1x)
        g_al = rgb_al[1]

        # Batched gather & FFT shift measurement on surface APs
        ap_ids_gpu = cp.asarray(ap_ids, dtype=cp.int32)
        ay0 = ys0_all[ap_ids_gpu]
        ax0 = xs0_all[ap_ids_gpu]
        # Gather (M, ap_sz, ap_sz)
        yy = ay0[:, None, None] + py_off[None, :, :]
        xx = ax0[:, None, None] + px_off[None, :, :]
        mov_patches = g_al[yy, xx]
        ref_fc_sub = ref_fc_all[ap_ids_gpu]
        pdx, pdy, pk = batched_ap_shifts(ref_fc_sub, mov_patches, win_ap, bp_ap)

        surf_mask = cp.asarray(is_surf[ap_ids])
        good = surf_mask & (pk > 0.12) & (cp.abs(pdx) <= max_shift_px) & (cp.abs(pdy) <= max_shift_px)
        pdx_c = cp.where(good, pdx, 0.0).astype(cp.float32)
        pdy_c = cp.where(good, pdy, 0.0).astype(cp.float32)
        if idx_f % 20 == 0:
            n_pairs += int(cp.sum(surf_mask))
            n_shifted += int(cp.sum(good))
            if int(cp.sum(good)) > 0:
                shift_mags.append(float(cp.mean(cp.hypot(pdx_c[good], pdy_c[good]))))

        # Launch fused bicubic patch blend kernel!
        total_threads = M * out_ap * out_ap
        block = 256
        grid = (total_threads + block - 1) // block
        _AP_BLEND_KERNEL(
            (grid,), (block,),
            (
                rgb_al, np.int32(ROI_SIZE), np.int32(ROI_SIZE),
                ay0, ax0, pdy_c, pdx_c, cp.asarray(ap_ws, dtype=cp.float32),
                win2d_gpu, np.int32(out_ap), np.int32(SCALE),
                num, den, np.int32(M),
            ),
        )

    out = cp.where(den[None, :, :] > 1e-6, num / cp.maximum(den[None, :, :], 1e-6), 0.0)
    # Fill extreme corners not covered by any AP using 0
    arr = cp.asnumpy(out)
    el = time.time() - t0
    qc_frac = float(n_shifted / max(n_pairs, 1))
    mean_sh = float(np.mean(shift_mags)) if shift_mags else 0.0
    print(
        f"  [{name}] frames_touched={len(active_frames)} | APs={n_ap} | k/AP={k_keep if parity_filter is None else k_keep//2}"
        f" | local_shift_ok={qc_frac:.3f} (mean={mean_sh:.3f} px 1x) | {el:.1f}s"
    )
    return arr, {"frames_touched": len(active_frames), "n_ap": n_ap, "local_shift_ok_frac": round(qc_frac, 4), "mean_local_shift_px_1x": round(mean_sh, 4), "elapsed_s": round(el, 1)}


def grad_ncc_shift(ref, mov, max_s=4):
    rs = gaussian_filter(ref, 1.2)
    ms = gaussian_filter(mov, 1.2)
    rg = np.hypot(*np.gradient(rs))
    mg = np.hypot(*np.gradient(ms))
    rg = rg - rg.mean()
    mg = mg - mg.mean()
    wy = np.hanning(rg.shape[0])[:, None]
    wx = np.hanning(rg.shape[1])[None, :]
    cc = np.fft.ifft2(np.conj(np.fft.fft2(rg * wy * wx)) * np.fft.fft2(mg * wy * wx)).real
    cc_s = np.fft.fftshift(cc)
    cy, cx = cc_s.shape[0] // 2, cc_s.shape[1] // 2
    sub = cc_s[cy - max_s:cy + max_s + 1, cx - max_s:cx + max_s + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    c0 = sub[iy, ix]
    dy_s = np.clip(0.5 * (sub[max(0, iy - 1), ix] - sub[min(2 * max_s, iy + 1), ix]) / (sub[max(0, iy - 1), ix] - 2 * c0 + sub[min(2 * max_s, iy + 1), ix] + 1e-9), -0.5, 0.5)
    dx_s = np.clip(0.5 * (sub[iy, max(0, ix - 1)] - sub[iy, min(2 * max_s, ix + 1)]) / (sub[iy, max(0, ix - 1)] - 2 * c0 + sub[iy, min(2 * max_s, ix + 1)] + 1e-9), -0.5, 0.5)
    return float((ix - max_s) + dx_s), float((iy - max_s) + dy_s)


def align_rgb_dispersion(rgb_chw):
    sl = (slice(360, 1040), slice(360, 1040))
    rx, ry = grad_ncc_shift(rgb_chw[1][sl], rgb_chw[0][sl])
    bx, by = grad_ncc_shift(rgb_chw[1][sl], rgb_chw[2][sl])
    out = rgb_chw.copy()
    # Note: shift of mov relative to ref = (dx, dy) means shifting mov by (-dy, -dx) aligns it onto ref!
    out[0] = ndi_shift(rgb_chw[0], (-ry, -rx), order=3, mode="constant", cval=0.0)
    out[2] = ndi_shift(rgb_chw[2], (-by, -bx), order=3, mode="constant", cval=0.0)
    # Verify residual!
    rrx, rry = grad_ncc_shift(out[1][sl], out[0][sl])
    bbx, bby = grad_ncc_shift(out[1][sl], out[2][sl])
    return out, {
        "r_minus_g_before_px": [round(rx, 4), round(ry, 4)],
        "b_minus_g_before_px": [round(bx, 4), round(by, 4)],
        "r_minus_g_after_px": [round(rrx, 4), round(rry, 4)],
        "b_minus_g_after_px": [round(bbx, 4), round(bby, 4)],
    }


def check_fft_spike(img2d):
    res = {}
    for nm, p in [("sky", img2d[20:220, 20:220]), ("disk", img2d[450:650, 450:650])]:
        F = np.abs(np.fft.fftshift(np.fft.fft2(p - p.mean())))
        h, w = F.shape
        cy, cx = h // 2, w // 2
        F[cy - 4:cy + 5, cx - 4:cx + 5] = 0
        q = float(F[cy + 48:cy + 53, cx + 48:cx + 53].max())
        res[f"{nm}_05_05_ratio"] = round(q / max(float(np.median(F)), 1e-9), 2)
        res[f"{nm}_std"] = round(float(p.std()), 4)
    return res


def measure_limb_psf_full(img2d, pix_arcsec):
    m = img2d > max(12.0, float(np.percentile(img2d, 65)) * 0.25)
    ys, xs = np.where(m)
    cy, cx = float(ys.mean()), float(xs.mean())
    r_est = 0.5 * np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min()))
    rs = np.linspace(r_est - 22.0, r_est + 22.0, 221)
    dr = rs[1] - rs[0]
    grads, profs, lsfs = [], [], []
    for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        xr = cx + rs * np.cos(ang)
        yr = cy + rs * np.sin(ang)
        if xr.min() < 2 or yr.min() < 2 or xr.max() >= img2d.shape[1] - 2 or yr.max() >= img2d.shape[0] - 2:
            continue
        p = map_coordinates(img2d, [yr, xr], order=3, mode="nearest")
        gr = float(np.max(np.maximum(0.0, -np.gradient(p, dr))))
        grads.append(gr)
        profs.append(p)
        hi, lo = float(np.median(p[:30])), float(np.median(p[-30:]))
        if hi - lo > 40.0:
            lsf = -np.gradient((p - lo) / (hi - lo), dr)
            pk_i = int(np.argmax(lsf))
            if lsf[pk_i] > 0.14 and 30 < pk_i < len(rs) - 30:
                lsfs.append(np.interp(np.linspace(-10, 10, 101), rs - rs[pk_i], lsf))
    thr = np.percentile(grads, 75)
    esf_fwhms = []
    for gr, p in zip(grads, profs):
        if gr < thr:
            continue
        hi, lo = float(np.median(p[:35])), float(np.median(p[-35:]))
        if hi - lo < 15.0:
            continue
        pn = (p - lo) / (hi - lo)
        i90 = np.where(pn < 0.90)[0]
        i10 = np.where(pn < 0.10)[0]
        if len(i90) and len(i10) and i10[0] > i90[0]:
            esf_fwhms.append(0.919 * float(rs[i10[0]] - rs[i90[0]]) * pix_arcsec)

    lsf_med = np.median(lsfs, axis=0)
    lsf_med /= np.max(lsf_med)
    xx = np.linspace(-10, 10, 101)
    pg, _ = curve_fit(lambda x, s, a, c: a * np.exp(-0.5 * (x / s) ** 2) + c, xx, lsf_med, p0=[1.3, 1.0, 0.0])
    pm, _ = curve_fit(
        lambda x, al, bt, a, c: a * (1.0 + (x / al) ** 2) ** (-bt) + c,
        xx, lsf_med, p0=[2.2, 2.3, 1.0, 0.0], bounds=([0.2, 0.6, 0.5, -0.1], [10.0, 20.0, 1.5, 0.1]),
    )
    g_rms = float(np.sqrt(np.mean((lsf_med - pg[1] * np.exp(-0.5 * (xx / pg[0]) ** 2) - pg[2]) ** 2)))
    m_rms = float(np.sqrt(np.mean((lsf_med - pm[2] * (1.0 + (xx / pm[0]) ** 2) ** (-pm[1]) - pm[3]) ** 2)))
    fwhm_g = float(2.3548 * abs(pg[0]) * pix_arcsec)
    fwhm_m = float(2.0 * pm[0] * np.sqrt(2.0 ** (1.0 / pm[1]) - 1.0) * pix_arcsec)
    return {
        "esf_10_90_fwhm_arcsec": round(float(np.median(esf_fwhms)), 3),
        "esf_p25_p75_arcsec": [round(float(np.percentile(esf_fwhms, 25)), 3), round(float(np.percentile(esf_fwhms, 75)), 3)],
        "gauss_fwhm_arcsec": round(fwhm_g, 3),
        "gauss_sigma_px": round(abs(float(pg[0])), 4),
        "gauss_rmse": round(g_rms, 4),
        "moffat_fwhm_arcsec": round(fwhm_m, 3),
        "moffat_alpha_px": round(float(pm[0]), 4),
        "moffat_beta": round(float(pm[1]), 4),
        "moffat_rmse": round(m_rms, 4),
        "n_rays_lsf": len(lsfs),
    }


def compute_frc(img_a, img_b):
    h, w = img_a.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    fa = np.fft.fftshift(np.fft.fft2((img_a - np.mean(img_a)) * win))
    fb = np.fft.fftshift(np.fft.fft2((img_b - np.mean(img_b)) * win))
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2).astype(np.int32)
    rmax = min(h, w) // 2
    num = np.bincount(rr.ravel(), (fa * np.conj(fb)).real.ravel(), minlength=rmax + 1)[:rmax]
    da = np.bincount(rr.ravel(), (np.abs(fa) ** 2).ravel(), minlength=rmax + 1)[:rmax]
    db = np.bincount(rr.ravel(), (np.abs(fb) ** 2).ravel(), minlength=rmax + 1)[:rmax]
    frc = num / np.sqrt(np.maximum(da * db, 1e-12))
    freqs = np.arange(rmax) / float(rmax)
    start = max(5, int(0.05 * rmax))
    below143 = np.where(frc[start:] < 0.143)[0]
    below05 = np.where(frc[start:] < 0.5)[0]
    c143 = float(freqs[start + below143[0]]) if len(below143) else 1.0
    c05 = float(freqs[start + below05[0]]) if len(below05) else 1.0
    return freqs, frc, c143, c05


def save_fits(name, arr, meta=None):
    hdu = fits.PrimaryHDU(arr.astype(np.float32))
    hdu.header["TELESCOP"] = "ZWO Seestar S30 Pro"
    hdu.header["INSTRUME"] = "IMX585_GRBG"
    hdu.header["PIXSCALE"] = round(PLATE_2X, 5)
    hdu.header["DEMOSAIC"] = "Malvar-He-Cutler-2004"
    if meta:
        for k, v in meta.items():
            hdu.header[k] = v
    p = os.path.join(OUT_STACK_DIR, name)
    hdu.writeto(p, overwrite=True)
    return p


def main():
    t0 = time.time()
    tbl = load_table(TABLE_CSV)
    with open(V2_REPORT, "r", encoding="utf-8") as f:
        v2r = json.load(f)
    slope_a = float(v2r["rotation_calibration"]["fit_slope_a"])
    intercept_b = float(v2r["rotation_calibration"]["fit_intercept_b_deg"])
    n_tot = len(tbl["global_idx"])
    mm = np.memmap(ROI_BIN, dtype=np.uint8, mode="r", shape=(n_tot, ROI_SIZE, ROI_SIZE))

    # Pick sharpest RAW-002 frame (matches V2 ref_idx=6987)
    v2_good = np.where((tbl["video_id"] == 2) & (tbl["good_trans"] > 0.5))[0]
    ref_idx = int(v2_good[np.argmax(tbl["q_score"][v2_good])])
    q_ref = float(tbl["q_deg"][ref_idx])
    print(f"[V3] ref_idx={ref_idx}, rot_model={slope_a:.5f}*dq {intercept_b:+.5f} deg")

    # 1. Global V2-calibrated alignment using full Malvar G!
    win_g, bp_g = make_global_bp(ROI_SIZE)
    ref_g = malvar_g_only_gpu(mm[ref_idx], tbl["bg_g1"][ref_idx], tbl["bg_r"][ref_idx], tbl["bg_b"][ref_idx], tbl["bg_g2"][ref_idx])
    ref_fc_g = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win_g) * bp_g)

    good_idx = np.where(tbl["good_trans"] > 0.5)[0]
    shifts = np.zeros((n_tot, 2), dtype=np.float32)
    rots = np.zeros(n_tot, dtype=np.float32)
    peaks = np.zeros(n_tot, dtype=np.float32)

    ta = time.time()
    for c, gi in enumerate(good_idx):
        ang = float(slope_a * (tbl["q_deg"][gi] - q_ref) + intercept_b)
        rots[gi] = ang
        g = malvar_g_only_gpu(mm[gi], tbl["bg_g1"][gi], tbl["bg_r"][gi], tbl["bg_b"][gi], tbl["bg_g2"][gi])
        gr = cp_ndi.rotate(g, ang, reshape=False, order=1, mode="constant", cval=0.0) if abs(ang) > 1e-4 else g
        dx, dy, pk = align_single_shift(ref_fc_g, gr, win_g, bp_g)
        shifts[gi, 0] = dx
        shifts[gi, 1] = dy
        peaks[gi] = pk
    ok_al = (tbl["good_trans"] > 0.5) & (peaks > 0.08) & (np.abs(shifts[:, 0]) < 50.0) & (np.abs(shifts[:, 1]) < 50.0)
    print(f"[V3] Global Malvar align done in {time.time()-ta:.1f}s | pass={ok_al.sum()}/{len(good_idx)} | med_peak={np.median(peaks[ok_al]):.4f}")

    # 2. Isolated ablation: Global Malvar+Cubic2x on RAW-002 top 15% (proves 0.707 Nyq artifact fix!)
    v2_ok = np.where(ok_al & (tbl["video_id"] == 2))[0]
    v2_by_q = v2_ok[np.argsort(tbl["q_score"][v2_ok])[::-1]]
    m_glob = v2_by_q[:int(0.15 * len(v2_by_q))]
    w_glob = (np.clip(tbl["q_score"][m_glob], 0.05, 1.0) ** 2).astype(np.float32)
    t1 = time.time()
    stk_glob = cp.asnumpy(stack_global_malvar_2x(mm, tbl, m_glob, shifts, rots, w_glob))
    print(f"[V3] Global Malvar top15% (N={len(m_glob)}) stacked in {time.time()-t1:.1f}s")
    save_fits("v3_global_malvar_top15_2x.fits", stk_glob, {"NFRAMES": len(m_glob), "METHOD": "GLOBAL_MALVAR"})

    # Crisp 1x reference from global Malvar stack (downsampled via average 2x2) for Local-AP correlation!
    ref_2x_g = cp.asarray(stk_glob[1], dtype=cp.float32)
    ref_g_1x = 0.25 * (ref_2x_g[0::2, 0::2] + ref_2x_g[0::2, 1::2] + ref_2x_g[1::2, 0::2] + ref_2x_g[1::2, 1::2])

    # Precompute 1x coordinate grid
    ys_1x, xs_1x = cp.meshgrid(cp.arange(ROI_SIZE, dtype=cp.float32), cp.arange(ROI_SIZE, dtype=cp.float32), indexing="ij")

    # 3. Score ALL ok frames independently per AP! (AP=48 stride=24 AND AP=64 stride=32)
    all_ok = np.where(ok_al)[0]
    # Use all RAW-002 + top 50% RAW-001 (fast, high-quality pool ~7,500 frames)
    v1_ok = np.where(ok_al & (tbl["video_id"] == 1))[0]
    cand_all = np.sort(np.concatenate([v2_ok, v1_ok[np.argsort(tbl["q_score"][v1_ok])[::-1][:len(v1_ok)//2]]]))
    print(f"[V3] Local-AP candidate pool: {len(cand_all)} frames (RAW-002={len(v2_ok)}, RAW-001_top50={len(cand_all)-len(v2_ok)})")

    report = {
        "ref_idx": ref_idx,
        "rot_slope": slope_a,
        "rot_intercept": intercept_b,
        "n_aligned_ok": int(ok_al.sum()),
        "cand_pool": int(len(cand_all)),
        "variants": {},
    }

    # Global ablation metrics
    report["variants"]["v3_global_malvar_top15"] = {
        "fft_check": check_fft_spike(stk_glob[1]),
        "psf": measure_limb_psf_full(stk_glob[1], PLATE_2X),
    }
    print("  [v3_global_malvar_top15] FFT:", report["variants"]["v3_global_malvar_top15"]["fft_check"])
    print("  [v3_global_malvar_top15] PSF:", report["variants"]["v3_global_malvar_top15"]["psf"])

    # Run AP=48 (stride=24) & AP=64 (stride=32) suites!
    configs = [
        (64, 32, [("v3_ap64_top10", 0.10)]),
        (48, 24, [("v3_ap48_top15", 0.15), ("v3_ap48_top10", 0.10), ("v3_ap48_top5", 0.05)]),
    ]
    best_name, best_arr, best_fwhm = "v3_global_malvar_top15", stk_glob, report["variants"]["v3_global_malvar_top15"]["psf"]["moffat_fwhm_arcsec"]

    for ap_sz, stride, runs in configs:
        ys0, xs0, is_surf = build_ap_grid(ref_g_1x, ap_sz, stride, min_max_val=8.0)
        print(f"\n[V3] AP={ap_sz} stride={stride}: {len(ys0)} active APs ({int(is_surf.sum())} surface APs)")
        q_mat = score_frames_per_ap(mm, tbl, cand_all, shifts, rots, ys0, xs0, ap_sz, xs_1x, ys_1x)
        # Precompute reference patch FFTs & Hann^2 blend window
        win_ap, bp_ap = make_ap_bp(ap_sz)
        ref_fc_list = []
        for y0, x0 in zip(ys0, xs0):
            p = ref_g_1x[y0:y0 + ap_sz, x0:x0 + ap_sz]
            ref_fc_list.append(cp.conj(cp.fft.fft2((p - cp.mean(p)) * win_ap) * bp_ap))
        ref_fc_all = cp.stack(ref_fc_list, axis=0)
        w1 = np.hanning(ap_sz * SCALE).astype(np.float32)
        win2d_gpu = cp.asarray((w1[:, None] * w1[None, :]) ** 1.0, dtype=cp.float32)

        for rname, frac in runs:
            arr, info = run_local_ap_stack(
                rname, mm, tbl, cand_all, shifts, rots, ref_g_1x, q_mat, ys0, xs0, is_surf,
                ap_sz, frac, win_ap, bp_ap, ref_fc_all, win2d_gpu, xs_1x, ys_1x,
            )
            fft_c = check_fft_spike(arr[1])
            psf_c = measure_limb_psf_full(arr[1], PLATE_2X)
            save_fits(f"{rname}_2x.fits", arr, {"APSIZE": ap_sz, "STRIDE": stride, "TOPFRAC": frac})
            report["variants"][rname] = {"meta": info, "fft_check": fft_c, "psf": psf_c}
            print(f"    FFT: {fft_c} | PSF Moffat={psf_c['moffat_fwhm_arcsec']}\" Gauss={psf_c['gauss_fwhm_arcsec']}\" ESF={psf_c['esf_10_90_fwhm_arcsec']}\"")
            if psf_c["moffat_fwhm_arcsec"] < best_fwhm:
                best_fwhm = psf_c["moffat_fwhm_arcsec"]
                best_name = rname
                best_arr = arr

        # Also run honest split-half FRC on the AP=48 top 10% (zero 0.707 Nyq bias!)
        if ap_sz == 48:
            print("\n[V3] Computing HONEST split-half FRC on v3_ap48_top10...")
            ha, _ = run_local_ap_stack(
                "v3_ap48_top10_halfA", mm, tbl, cand_all, shifts, rots, ref_g_1x, q_mat, ys0, xs0, is_surf,
                ap_sz, 0.10, win_ap, bp_ap, ref_fc_all, win2d_gpu, xs_1x, ys_1x, parity_filter=0,
            )
            hb, _ = run_local_ap_stack(
                "v3_ap48_top10_halfB", mm, tbl, cand_all, shifts, rots, ref_g_1x, q_mat, ys0, xs0, is_surf,
                ap_sz, 0.10, win_ap, bp_ap, ref_fc_all, win2d_gpu, xs_1x, ys_1x, parity_filter=1,
            )
            c = OUT_SIZE // 2
            hw_c = 520
            freqs, frc, c143, c05 = compute_frc(ha[1, c - hw_c:c + hw_c, c - hw_c:c + hw_c], hb[1, c - hw_c:c + hw_c, c - hw_c:c + hw_c])
            np.savez(os.path.join(OUT_STACK_DIR, "frc_v3_ap48_top10.npz"), freqs=freqs, frc=frc, cut143=c143, cut05=c05, pix_arcsec=PLATE_2X)
            report["honest_frc_v3_ap48_top10"] = {
                "cut_0143_nyq": round(c143, 4),
                "cut_05_nyq": round(c05, 4),
                "res_0143_arcsec": round(2.0 * PLATE_2X / max(c143, 1e-3), 3),
                "res_05_arcsec": round(2.0 * PLATE_2X / max(c05, 1e-3), 3),
                "frc_at_0709_nyq": round(float(frc[int(round(0.709 * (len(freqs) - 1)))]), 4),
            }
            print("    HONEST FRC v3_ap48_top10:", report["honest_frc_v3_ap48_top10"])

    # 4. Compute atmospheric-dispersion-aligned & background-zeroed WINNER!
    # Also compute dispersion-aligned RAW global Malvar & ALL AP stacks so postprocess can pick the sharpest visually too
    print(f"\n[V3] Winner by Moffat limb FWHM: {best_name} ({best_fwhm:.3f}\")")
    disp_arr, disp_info = align_rgb_dispersion(best_arr)
    # Remove any residual sky pedestal using outer corners median
    for ch in range(3):
        corners = np.concatenate([
            disp_arr[ch, 10:120, 10:120].ravel(),
            disp_arr[ch, 10:120, -120:-10].ravel(),
            disp_arr[ch, -120:-10, 10:120].ravel(),
            disp_arr[ch, -120:-10, -120:-10].ravel(),
        ])
        disp_arr[ch] = np.clip(disp_arr[ch] - float(np.median(corners)), 0.0, None)
    save_fits("v3_winner_disp_aligned_2x.fits", disp_arr, {"SOURCE": best_name})
    report["winner"] = best_name
    report["dispersion_alignment"] = disp_info
    report["total_s"] = round(time.time() - t0, 1)
    print("[V3] RGB dispersion align:", disp_info)

    with open(os.path.join(OUT_STACK_DIR, "v3_stack_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nDONE V3 LOCAL-AP STACKING in {report['total_s']}s -> {OUT_STACK_DIR}")


if __name__ == "__main__":
    main()
