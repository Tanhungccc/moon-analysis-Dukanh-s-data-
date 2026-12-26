import json
import os
import time
import numpy as np
import cupy as cp
from cupyx.scipy import ndimage as cp_ndi
from astropy.io import fits

WORK = r"D:\tmp\lunar_stack_20261225"
ROI_BIN = os.path.join(WORK, "analysis", "rois_raw8.bin")
TABLE_CSV = os.path.join(WORK, "analysis", "frame_table.csv")
STACK_DIR = os.path.join(WORK, "stacks")
ROI_SIZE = 704
HALF = ROI_SIZE // 2  # 352


def load_table(path):
    with open(path, "r", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    arr = np.array(rows, dtype=np.float64)
    return {k: arr[:, i] for i, k in enumerate(hdr)}


def green_half_gpu(roi_u8, bg_g1, bg_g2):
    a = cp.asarray(roi_u8, dtype=cp.float32)
    g1 = a[0::2, 0::2] - bg_g1
    g2 = a[1::2, 1::2] - bg_g2
    return 0.5 * (g1 + g2)


def make_highpass_window(size):
    w = cp.hanning(size).astype(cp.float32)
    win = w[:, None] * w[None, :]
    yy, xx = cp.meshgrid(cp.fft.fftfreq(size), cp.fft.fftfreq(size), indexing="ij")
    rr = cp.sqrt(xx * xx + yy * yy)
    # Band-pass keeping crater edges & maria boundaries (avoid DC and pixel-scale noise)
    bp = cp.exp(-0.5 * (rr / 0.22) ** 2) * (1.0 - cp.exp(-0.5 * (rr / 0.015) ** 2))
    return win, bp.astype(cp.float32)


def phase_corr_shift(ref_fft_conj, img, win, bp):
    f = cp.fft.fft2((img - cp.mean(img)) * win) * bp
    r = ref_fft_conj * f
    r /= (cp.abs(r) + 1e-8)
    cc = cp.fft.ifft2(r).real
    h, w = cc.shape
    idx = int(cp.argmax(cc))
    iy, ix = divmod(idx, w)
    peak = float(cc[iy, ix])
    # Parabolic sub-pixel peak
    dym = float(cc[(iy - 1) % h, ix])
    dy0 = peak
    dyp = float(cc[(iy + 1) % h, ix])
    dxm = float(cc[iy, (ix - 1) % w])
    dxp = float(cc[iy, (ix + 1) % w])
    dy_sub = 0.5 * (dym - dyp) / (dym - 2.0 * dy0 + dyp + 1e-8)
    dx_sub = 0.5 * (dxm - dxp) / (dxm - 2.0 * dx0_safe(dy0) + dxp + 1e-8)
    dy_sub = float(np.clip(dy_sub, -0.5, 0.5))
    dx_sub = float(np.clip(dx_sub, -0.5, 0.5))
    if iy > h // 2:
        iy -= h
    if ix > w // 2:
        ix -= w
    # Note: cc = IFFT(conj(F(ref)) * F(img)) peaks at shift such that img rolled by (-iy, -ix) aligns to ref
    return -float(dx_sub + ix), -float(dy_sub + iy), peak


def dx0_safe(v):
    return v


def verify_rotation_sign(mm, tbl, ref_idx, win, bp):
    # Pick 6 frames spread across RAW-001 start -> RAW-002 end to verify sign of parallactic rotation
    valid = np.where((tbl["good_trans"] > 0.5))[0]
    sample_idx = valid[np.linspace(0, len(valid) - 1, 7, dtype=int)]
    q_ref = tbl["q_deg"][ref_idx]
    ref_g = green_half_gpu(
        mm[ref_idx], float(tbl["bg_g1"][ref_idx]), float(tbl["bg_g2"][ref_idx])
    )
    ref_fft_conj = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win) * bp)

    scores = {"plus": [], "minus": [], "zero": []}
    angles_seen = []
    measured_best = []
    for gi in sample_idx:
        dq = float(tbl["q_deg"][gi] - q_ref)
        angles_seen.append(dq)
        g = green_half_gpu(mm[gi], float(tbl["bg_g1"][gi]), float(tbl["bg_g2"][gi]))
        for label, ang in [("plus", dq), ("minus", -dq), ("zero", 0.0)]:
            gr = cp_ndi.rotate(g, ang, reshape=False, order=1, mode="constant", cval=0.0) if abs(ang) > 1e-4 else g
            _, _, pk = phase_corr_shift(ref_fft_conj, gr, win, bp)
            scores[label].append(pk)
        # Fine empirical angle scan around expected (-2.5 .. +2.5 deg step 0.1 deg)
        best_pk, best_a = -1.0, 0.0
        for a in np.linspace(-2.5, 2.5, 51):
            gr = cp_ndi.rotate(g, float(a), reshape=False, order=1, mode="constant", cval=0.0)
            _, _, pk = phase_corr_shift(ref_fft_conj, gr, win, bp)
            if pk > best_pk:
                best_pk, best_a = pk, float(a)
        measured_best.append((float(gi), round(dq, 3), round(best_a, 2), round(best_pk, 4)))

    m_plus = float(np.mean(scores["plus"]))
    m_minus = float(np.mean(scores["minus"]))
    m_zero = float(np.mean(scores["zero"]))
    sign = 1.0 if m_plus >= m_minus else -1.0
    print(f"[ROT-VERIFY] mean peak corr: plus(+dq)={m_plus:.4f}, minus(-dq)={m_minus:.4f}, zero={m_zero:.4f} -> chosen sign={sign:+.0f}")
    for row in measured_best:
        print(f"  gi={row[0]:4.0f} | dq={row[1]:+6.3f} deg | empirical_best={row[2]:+5.2f} deg (peak={row[3]:.4f})")
    return sign, {"mean_plus": m_plus, "mean_minus": m_minus, "mean_zero": m_zero, "sign": sign, "samples": measured_best}


def drizzle_bayer_gpu(mm, tbl, indices, shifts_xy, rots_deg, weights, scale=2, drop=0.72, ref_clip=None, sigma_clip=3.5):
    # True Bayer Drizzle (Fruchter & Hook 2002) using exact GRBG parity:
    # (0,0)=G1 -> ch1, (0,1)=R -> ch0, (1,0)=B -> ch2, (1,1)=G2 -> ch1
    out_sz = ROI_SIZE * scale
    num = cp.zeros((3, out_sz, out_sz), dtype=cp.float32)
    den = cp.zeros((3, out_sz, out_sz), dtype=cp.float32)

    cx = ROI_SIZE * 0.5
    cy = ROI_SIZE * 0.5
    ox_c = out_sz * 0.5
    oy_c = out_sz * 0.5

    # Precompute pixel coordinates once per Bayer sub-lattice (352x352 each)
    ys0, xs0 = cp.meshgrid(
        cp.arange(0, ROI_SIZE, 2, dtype=cp.float32),
        cp.arange(0, ROI_SIZE, 2, dtype=cp.float32),
        indexing="ij",
    )
    # Center of each pixel in continuous coordinates
    sub_defs = [
        (0, 0, 1, "bg_g1", ys0, xs0),
        (0, 1, 0, "bg_r",  ys0, xs0 + 1.0),
        (1, 0, 2, "bg_b",  ys0 + 1.0, xs0),
        (1, 1, 1, "bg_g2", ys0 + 1.0, xs0 + 1.0),
    ]
    # Note: drop bilinear splat footprint spreads mass across nearest 2x2 output pixels scaled by drop
    inv_drop = 1.0 / max(drop, 0.25)

    for k, gi in enumerate(indices):
        raw = cp.asarray(mm[gi], dtype=cp.float32)
        dx, dy = float(shifts_xy[k, 0]), float(shifts_xy[k, 1])
        ang = np.radians(float(rots_deg[k]))
        # Match cp_ndi.rotate(img, rot_deg): positive angle rotates CCW in (y down, x right) image coords
        co = np.float32(np.cos(ang))
        si = np.float32(np.sin(ang))
        fw = np.float32(weights[k])

        for (py, px, ch, bg_key, gy, gx) in sub_defs:
            bg_val = np.float32(tbl[bg_key][gi])
            vals = raw[py::2, px::2] - bg_val
            # Forward map input pixel (gx, gy) -> output coord (ox, oy)
            # cp_ndi.rotate by +ang CCW in (y down): x' = co*x + si*y, y' = -si*x + co*y
            xrel = gx - cx
            yrel = gy - cy
            rx = co * xrel + si * yrel + dx
            ry = -si * xrel + co * yrel + dy
            ox = rx * scale + ox_c
            oy = ry * scale + oy_c

            x0 = cp.floor(ox).astype(cp.int32)
            y0 = cp.floor(oy).astype(cp.int32)
            fx = ox - x0.astype(cp.float32)
            fy = oy - y0.astype(cp.float32)
            # Sharper footprint for smaller drop fraction (concentrates weight at nearest output pixel)
            # Map [0,1] bilinear weights through drop sharpening around pixel center
            wx1 = cp.clip((fx - 0.5) * inv_drop + 0.5, 0.0, 1.0)
            wy1 = cp.clip((fy - 0.5) * inv_drop + 0.5, 0.0, 1.0)
            wx0 = 1.0 - wx1
            wy0 = 1.0 - wy1

            valid = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < out_sz) & (y0 + 1 < out_sz)
            if ref_clip is not None:
                rx_i = cp.clip(cp.round(ox).astype(cp.int32), 0, out_sz - 1)
                ry_i = cp.clip(cp.round(oy).astype(cp.int32), 0, out_sz - 1)
                ref_v = ref_clip[ch, ry_i, rx_i]
                # Poisson + read-noise envelope scaled for single RAW8 ADU sample
                sig_est = cp.sqrt(cp.maximum(ref_v, 1.0) * 1.15 + 4.0)
                valid &= (cp.abs(vals - ref_v) <= sigma_clip * sig_est)

            x0v = x0[valid]
            y0v = y0[valid]
            vv = vals[valid]
            ww00 = (wx0 * wy0)[valid] * fw
            ww10 = (wx1 * wy0)[valid] * fw
            ww01 = (wx0 * wy1)[valid] * fw
            ww11 = (wx1 * wy1)[valid] * fw

            idx00 = y0v * out_sz + x0v
            idx10 = idx00 + 1
            idx01 = idx00 + out_sz
            idx11 = idx01 + 1

            n_flat = num[ch].ravel()
            d_flat = den[ch].ravel()
            cp.add.at(n_flat, idx00, vv * ww00)
            cp.add.at(d_flat, idx00, ww00)
            cp.add.at(n_flat, idx10, vv * ww10)
            cp.add.at(d_flat, idx10, ww10)
            cp.add.at(n_flat, idx01, vv * ww01)
            cp.add.at(d_flat, idx01, ww01)
            cp.add.at(n_flat, idx11, vv * ww11)
            cp.add.at(d_flat, idx11, ww11)

    out = cp.where(den > 1e-6, num / cp.maximum(den, 1e-6), 0.0)
    return out


def simple_demosaic_grbg(raw_u8, bg_g1, bg_r, bg_b, bg_g2):
    a = raw_u8.astype(np.float32)
    h, w = a.shape
    bg = np.array([[bg_g1, bg_r], [bg_b, bg_g2]], dtype=np.float32)
    v = a - bg[np.arange(h)[:, None] & 1, np.arange(w)[None, :] & 1]
    out = np.zeros((3, h, w), dtype=np.float32)
    # Bilinear
    from scipy.ndimage import convolve
    k_g = np.array([[0, 0.25, 0], [0.25, 1.0, 0.25], [0, 0.25, 0]], dtype=np.float32)
    k_h = np.array([[0, 0, 0], [0.5, 1.0, 0.5], [0, 0, 0]], dtype=np.float32)
    k_v = np.array([[0, 0.5, 0], [0, 1.0, 0], [0, 0.5, 0]], dtype=np.float32)
    k_d = np.array([[0.25, 0, 0.25], [0, 1.0, 0], [0.25, 0, 0.25]], dtype=np.float32)
    m_g1 = np.zeros_like(v); m_g1[0::2, 0::2] = v[0::2, 0::2]
    m_g2 = np.zeros_like(v); m_g2[1::2, 1::2] = v[1::2, 1::2]
    m_r = np.zeros_like(v);  m_r[0::2, 1::2] = v[0::2, 1::2]
    m_b = np.zeros_like(v);  m_b[1::2, 0::2] = v[1::2, 0::2]
    out[1] = convolve(m_g1 + m_g2, k_g, mode="nearest")
    out[0] = convolve(m_r, k_h, mode="nearest")
    out[0][1::2, 1::2] = convolve(m_r, k_v, mode="nearest")[1::2, 1::2]
    out[0][1::2, 0::2] = convolve(m_r, k_d, mode="nearest")[1::2, 0::2]
    out[2] = convolve(m_b, k_v, mode="nearest")
    out[2][0::2, 0::2] = convolve(m_b, k_h, mode="nearest")[0::2, 0::2]
    out[2][0::2, 1::2] = convolve(m_b, k_d, mode="nearest")[0::2, 1::2]
    return out


def compute_frc(img_a, img_b):
    # Fourier Ring Correlation on Green channel inside central disk crop
    h, w = img_a.shape
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    win = wy * wx
    fa = np.fft.fftshift(np.fft.fft2((img_a - np.mean(img_a)) * win))
    fb = np.fft.fftshift(np.fft.fft2((img_b - np.mean(img_b)) * win))
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2).astype(np.int32)
    rmax = min(h, w) // 2
    num = np.bincount(rr.ravel(), (fa * np.conj(fb)).real.ravel(), minlength=rmax + 1)[:rmax]
    da = np.bincount(rr.ravel(), (np.abs(fa) ** 2).ravel(), minlength=rmax + 1)[:rmax]
    db = np.bincount(rr.ravel(), (np.abs(fb) ** 2).ravel(), minlength=rmax + 1)[:rmax]
    frc = num / np.sqrt(np.maximum(da * db, 1e-12))
    freqs = np.arange(rmax) / float(rmax) # fraction of Nyquist
    # Find first crossing below 1/7 (~0.143) after frequency 0.05
    start = max(5, int(0.05 * rmax))
    below = np.where(frc[start:] < 0.143)[0]
    cutoff = float(freqs[start + below[0]]) if len(below) > 0 else 1.0
    # Also crossing below 0.5 (half-bit-like sharp metric)
    below05 = np.where(frc[start:] < 0.5)[0]
    cut05 = float(freqs[start + below05[0]]) if len(below05) > 0 else 1.0
    return freqs, frc, cutoff, cut05


def save_fits(name, arr_chw, header_extra=None):
    os.makedirs(STACK_DIR, exist_ok=True)
    hdu = fits.PrimaryHDU(arr_chw.astype(np.float32))
    hdu.header["TELESCOP"] = "ZWO Seestar S30 Pro"
    hdu.header["INSTRUME"] = "IMX585_GRBG"
    hdu.header["FOCALLEN"] = 160.0
    hdu.header["APERTURE"] = 30.0
    hdu.header["OBJECT"] = "Lunar"
    hdu.header["DATE-OBS"] = "2026-12-25T15:34:06.711796"
    if header_extra:
        for k, v in header_extra.items():
            hdu.header[k] = v
    p = os.path.join(STACK_DIR, name)
    hdu.writeto(p, overwrite=True)
    return p


def map_stack_gpu(mm, tbl, indices, global_shifts, rots_deg, weights, scale=2, patch_n=7):
    # Multi-point local alignment (MAP) on top of global de-rotated alignment:
    # Build initial crisp reference, measure local residual (dx,dy) on overlapping patches across the disk,
    # then drizzle each frame with smoothly interpolated bilinear shift field!
    ref = drizzle_bayer_gpu(mm, tbl, indices[:min(250, len(indices))], global_shifts[:min(250, len(indices))], rots_deg[:min(250, len(indices))], weights[:min(250, len(indices))], scale=1, drop=0.8)
    ref_g = ref[1] # (704, 704)
    p_sz = 128
    half_p = p_sz // 2
    centers = np.linspace(140, ROI_SIZE - 140, patch_n)
    win_p, bp_p = make_highpass_window(p_sz)
    ref_patches_conj = []
    for cy_p in centers:
        for cx_p in centers:
            y0, x0 = int(cy_p - half_p), int(cx_p - half_p)
            patch = ref_g[y0:y0 + p_sz, x0:x0 + p_sz]
            active = float(cp.mean(patch > 18.0)) > 0.25
            fc = cp.conj(cp.fft.fft2((patch - cp.mean(patch)) * win_p) * bp_p) if active else None
            ref_patches_conj.append((cy_p, cx_p, y0, x0, fc))

    out_sz = ROI_SIZE * scale
    num = cp.zeros((3, out_sz, out_sz), dtype=cp.float32)
    den = cp.zeros((3, out_sz, out_sz), dtype=cp.float32)
    cx_r = ROI_SIZE * 0.5
    cy_r = ROI_SIZE * 0.5
    ox_c = out_sz * 0.5
    oy_c = out_sz * 0.5

    # Precompute bilinear grid weights for the 7x7 MAP knots onto full-res (352x352 sub-lattice)
    ys_full, xs_full = cp.meshgrid(cp.arange(ROI_SIZE, dtype=cp.float32), cp.arange(ROI_SIZE, dtype=cp.float32), indexing="ij")
    c_cp = cp.asarray(centers, dtype=cp.float32)
    step = float(centers[1] - centers[0])

    # Precompute rotated grid coords for fast Green full-res local measurement
    for k, gi in enumerate(indices):
        raw = cp.asarray(mm[gi], dtype=cp.float32)
        bg = cp.array([[tbl["bg_g1"][gi], tbl["bg_r"][gi]], [tbl["bg_b"][gi], tbl["bg_g2"][gi]]], dtype=cp.float32)
        dx_g, dy_g = float(global_shifts[k, 0]), float(global_shifts[k, 1])
        ang = float(rots_deg[k])
        fw = np.float32(weights[k])

        # Build fast Green full-res approximation for patch correlation
        g_sub = cp.zeros((ROI_SIZE, ROI_SIZE), dtype=cp.float32)
        g_sub[0::2, 0::2] = raw[0::2, 0::2] - bg[0, 0]
        g_sub[1::2, 1::2] = raw[1::2, 1::2] - bg[1, 1]
        # Fill missing G with average of neighbors via quick shift
        g_full = g_sub.copy()
        g_full[0::2, 1::2] = 0.5 * (g_sub[0::2, 0::2] + cp.roll(g_sub[0::2, 0::2], -1, axis=1))
        g_full[1::2, 0::2] = 0.5 * (g_sub[1::2, 1::2] + cp.roll(g_sub[1::2, 1::2], 1, axis=1))
        g_al = cp_ndi.rotate(g_full, ang, reshape=False, order=1, mode="constant", cval=0.0)
        g_al = cp_ndi.shift(g_al, (dy_g, dx_g), order=1, mode="constant", cval=0.0)

        knot_dx = np.zeros((patch_n, patch_n), dtype=np.float32)
        knot_dy = np.zeros((patch_n, patch_n), dtype=np.float32)
        for idx_p, (cy_p, cx_p, y0, x0, fc) in enumerate(ref_patches_conj):
            if fc is None:
                continue
            p_cur = g_al[y0:y0 + p_sz, x0:x0 + p_sz]
            pdx, pdy, pk = phase_corr_shift(fc, p_cur, win_p, bp_p)
            if pk > 0.08 and abs(pdx) < 4.5 and abs(pdy) < 4.5:
                knot_dx[idx_p // patch_n, idx_p % patch_n] = pdx
                knot_dy[idx_p // patch_n, idx_p % patch_n] = pdy

        # Upsample knot residual shift field smoothly to full-res via zoom
        kdx_gpu = cp.asarray(knot_dx)
        kdy_gpu = cp.asarray(knot_dy)
        # Map pixel coordinates (y,x) to knot index space [0..patch_n-1]
        ky = cp.clip((ys_full - c_cp[0]) / step, 0.0, patch_n - 1.0001)
        kx = cp.clip((xs_full - c_cp[0]) / step, 0.0, patch_n - 1.0001)
        coords = cp.stack([ky, kx])
        rdx_map = cp_ndi.map_coordinates(kdx_gpu, coords, order=1, mode="nearest")
        rdy_map = cp_ndi.map_coordinates(kdy_gpu, coords, order=1, mode="nearest")

        # Drizzle each raw Bayer sub-pixel with global + local MAP shift!
        rad = np.radians(ang)
        co = np.float32(np.cos(rad))
        si = np.float32(np.sin(rad))
        for (py, px, ch, bval) in [(0, 0, 1, bg[0, 0]), (0, 1, 0, bg[0, 1]), (1, 0, 2, bg[1, 0]), (1, 1, 1, bg[1, 1])]:
            vals = raw[py::2, px::2] - bval
            gx = xs_full[py::2, px::2]
            gy = ys_full[py::2, px::2]
            rx = co * (gx - cx_r) + si * (gy - cy_r) + dx_g
            ry = -si * (gx - cx_r) + co * (gy - cy_r) + dy_g
            # Sample local correction at the globally aligned coord
            sy_i = cp.clip(cp.round(ry + cy_r).astype(cp.int32), 0, ROI_SIZE - 1)
            sx_i = cp.clip(cp.round(rx + cx_r).astype(cp.int32), 0, ROI_SIZE - 1)
            ox = (rx + rdx_map[sy_i, sx_i]) * scale + ox_c
            oy = (ry + rdy_map[sy_i, sx_i]) * scale + oy_c

            x0 = cp.floor(ox).astype(cp.int32)
            y0 = cp.floor(oy).astype(cp.int32)
            fx = ox - x0.astype(cp.float32)
            fy = oy - y0.astype(cp.float32)
            wx1 = cp.clip((fx - 0.5) / 0.72 + 0.5, 0.0, 1.0)
            wy1 = cp.clip((fy - 0.5) / 0.72 + 0.5, 0.0, 1.0)
            wx0, wy0 = 1.0 - wx1, 1.0 - wy1
            valid = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < out_sz) & (y0 + 1 < out_sz)
            x0v, y0v = x0[valid], y0[valid]
            vv = vals[valid]
            idx00 = y0v * out_sz + x0v
            n_f, d_f = num[ch].ravel(), den[ch].ravel()
            for off, ww in [(0, wx0 * wy0), (1, wx1 * wy0), (out_sz, wx0 * wy1), (out_sz + 1, wx1 * wy1)]:
                wv = ww[valid] * fw
                cp.add.at(n_f, idx00 + off, vv * wv)
                cp.add.at(d_f, idx00 + off, wv)

    return cp.where(den > 1e-6, num / cp.maximum(den, 1e-6), 0.0)


def main():
    t0 = time.time()
    tbl = load_table(TABLE_CSV)
    n_tot = len(tbl["global_idx"])
    mm = np.memmap(ROI_BIN, dtype=np.uint8, mode="r", shape=(n_tot, ROI_SIZE, ROI_SIZE))

    # Pick sharpest RAW-002 frame as global reference
    v2_good = np.where((tbl["video_id"] == 2) & (tbl["good_trans"] > 0.5))[0]
    ref_idx = int(v2_good[np.argmax(tbl["q_score"][v2_good])])
    q_ref = float(tbl["q_deg"][ref_idx])
    print(f"Reference frame: global_idx={ref_idx} (RAW-002 #{int(tbl['frame_idx'][ref_idx])}), q_score={tbl['q_score'][ref_idx]:.4f}, q_deg={q_ref:.4f}")

    # Save best single frame (1x demosaiced) as baseline
    best_1x = simple_demosaic_grbg(
        mm[ref_idx],
        float(tbl["bg_g1"][ref_idx]),
        float(tbl["bg_r"][ref_idx]),
        float(tbl["bg_b"][ref_idx]),
        float(tbl["bg_g2"][ref_idx]),
    )
    save_fits("baseline_single_best_1x.fits", best_1x, {"FRAMEIDX": ref_idx})

    win, bp = make_highpass_window(HALF)
    rot_sign, rot_info = verify_rotation_sign(mm, tbl, ref_idx, win, bp)

    # Align ALL good-transparency frames (both RAW-001 & RAW-002) with GPU FFT phase correlation!
    ref_g = green_half_gpu(mm[ref_idx], float(tbl["bg_g1"][ref_idx]), float(tbl["bg_g2"][ref_idx]))
    ref_fft_conj = cp.conj(cp.fft.fft2((ref_g - cp.mean(ref_g)) * win) * bp)

    good_idx = np.where(tbl["good_trans"] > 0.5)[0]
    shifts = np.zeros((n_tot, 2), dtype=np.float32)
    rots = np.zeros(n_tot, dtype=np.float32)
    peaks = np.zeros(n_tot, dtype=np.float32)

    print(f"Aligning {len(good_idx)} good-transparency frames on GPU...")
    ta = time.time()
    for c, gi in enumerate(good_idx):
        ang = float(rot_sign * (tbl["q_deg"][gi] - q_ref))
        rots[gi] = ang
        g = green_half_gpu(mm[gi], float(tbl["bg_g1"][gi]), float(tbl["bg_g2"][gi]))
        gr = cp_ndi.rotate(g, ang, reshape=False, order=1, mode="constant", cval=0.0) if abs(ang) > 1e-4 else g
        dx_h, dy_h, pk = phase_corr_shift(ref_fft_conj, gr, win, bp)
        shifts[gi, 0] = dx_h * 2.0
        shifts[gi, 1] = dy_h * 2.0
        peaks[gi] = pk
        if (c + 1) % 2000 == 0:
            print(f"  aligned {c+1}/{len(good_idx)} ({time.time()-ta:.1f}s)")
    print(f"Alignment done in {time.time()-ta:.1f}s | median peak={np.median(peaks[good_idx]):.4f}")

    # Filter out any rare bad-alignment frames (peak < 0.08 or shift > 50 px)
    ok_align = (tbl["good_trans"] > 0.5) & (peaks > 0.08) & (np.abs(shifts[:, 0]) < 50.0) & (np.abs(shifts[:, 1]) < 50.0)
    print(f"Frames passing alignment QC: {ok_align.sum()} / {len(good_idx)}")

    # Save alignment manifest for Rust SER export (top 2500 RAW-002 frames sorted chronologically!)
    v2_ok = np.where(ok_align & (tbl["video_id"] == 2))[0]
    v2_by_q = v2_ok[np.argsort(tbl["q_score"][v2_ok])[::-1]]
    all_ok = np.where(ok_align)[0]
    all_by_q = all_ok[np.argsort(tbl["q_score"][all_ok])[::-1]]

    ser_pick = np.sort(v2_by_q[:2500])
    man_path = os.path.join(WORK, "analysis", "alignment_manifest_top2500_v2.csv")
    with open(man_path, "w", encoding="utf-8") as f:
        f.write("global_idx,dx,dy,rot_deg,bg_g1,bg_r,bg_b,bg_g2\n")
        for gi in ser_pick:
            f.write(f"{int(gi)},{shifts[gi,0]:.4f},{shifts[gi,1]:.4f},{rots[gi]:.5f},{tbl['bg_g1'][gi]:.4f},{tbl['bg_r'][gi]:.4f},{tbl['bg_b'][gi]:.4f},{tbl['bg_g2'][gi]:.4f}\n")

    # Save full alignment table
    np.savez(
        os.path.join(WORK, "analysis", "alignment_results.npz"),
        ref_idx=ref_idx,
        rot_sign=rot_sign,
        shifts=shifts,
        rots=rots,
        peaks=peaks,
        ok_align=ok_align,
    )

    # Helper to run weighted stack + split-half FRC
    def run_stack(name, idxs, scale=2, derot=True, do_clip=True, drop=0.72, compute_split=True):
        ts = time.time()
        sh = shifts[idxs]
        if derot:
            rt = rots[idxs]
        else:
            # Re-align shifts WITHOUT rotation to make no-derot ablation strictly fair!
            rt = np.zeros(len(idxs), dtype=np.float32)
            sh_nd = np.zeros_like(sh)
            for k, gi in enumerate(idxs):
                g = green_half_gpu(mm[gi], float(tbl["bg_g1"][gi]), float(tbl["bg_g2"][gi]))
                dx_h, dy_h, _ = phase_corr_shift(ref_fft_conj, g, win, bp)
                sh_nd[k, 0] = dx_h * 2.0
                sh_nd[k, 1] = dy_h * 2.0
            sh = sh_nd
        qs = np.clip(tbl["q_score"][idxs], 0.05, 1.0)
        ws = (qs ** 2).astype(np.float32)

        if do_clip:
            ref_p1 = drizzle_bayer_gpu(mm, tbl, idxs[::max(1, len(idxs)//250)], sh[::max(1, len(idxs)//250)], rt[::max(1, len(idxs)//250)], ws[::max(1, len(idxs)//250)], scale=scale, drop=0.85)
            stk_gpu = drizzle_bayer_gpu(mm, tbl, idxs, sh, rt, ws, scale=scale, drop=drop, ref_clip=ref_p1, sigma_clip=3.5)
        else:
            stk_gpu = drizzle_bayer_gpu(mm, tbl, idxs, sh, rt, ws, scale=scale, drop=drop)
        stk = cp.asnumpy(stk_gpu)
        save_fits(f"{name}.fits", stk, {"NFRAMES": len(idxs), "SCALE": scale, "DEROT": int(derot), "DROP": drop})

        info = {"name": name, "n_frames": int(len(idxs)), "scale": scale, "derot": derot, "elapsed_s": round(time.time() - ts, 1)}
        if compute_split and len(idxs) >= 40:
            # Split-half independent stacks (even vs odd) for unbiased FRC resolution measurement!
            a_gpu = drizzle_bayer_gpu(mm, tbl, idxs[0::2], sh[0::2], rt[0::2], ws[0::2], scale=scale, drop=drop)
            b_gpu = drizzle_bayer_gpu(mm, tbl, idxs[1::2], sh[1::2], rt[1::2], ws[1::2], scale=scale, drop=drop)
            a_g = cp.asnumpy(a_gpu[1])
            b_g = cp.asnumpy(b_gpu[1])
            # Crop central 520*scale box covering Moon
            c = a_g.shape[0] // 2
            hw_c = 280 * scale
            freqs, frc, cut143, cut05 = compute_frc(a_g[c-hw_c:c+hw_c, c-hw_c:c+hw_c], b_g[c-hw_c:c+hw_c, c-hw_c:c+hw_c])
            # Convert Nyquist fraction -> arcsec resolution element (1 cycle / (2 * pix_scale / f))
            pix_arcsec = (206265.0 * 2.9e-3 / 160.0) / scale
            res_arcsec_143 = 2.0 * pix_arcsec / max(cut143, 1e-3)
            res_arcsec_05 = 2.0 * pix_arcsec / max(cut05, 1e-3)
            info["frc_cut_0143_nyq"] = round(cut143, 4)
            info["frc_cut_05_nyq"] = round(cut05, 4)
            info["frc_res_0143_arcsec"] = round(res_arcsec_143, 2)
            info["frc_res_05_arcsec"] = round(res_arcsec_05, 2)
            np.savez(os.path.join(STACK_DIR, f"frc_{name}.npz"), freqs=freqs, frc=frc, cut143=cut143, cut05=cut05, pix_arcsec=pix_arcsec)
            print(f"  [{name}] N={len(idxs)} ({scale}x, derot={derot}) | FRC(0.143)={cut143:.3f} Nyq ({res_arcsec_143:.2f}\") | FRC(0.5)={cut05:.3f} Nyq ({res_arcsec_05:.2f}\") | {info['elapsed_s']}s")
        else:
            print(f"  [{name}] N={len(idxs)} ({scale}x, derot={derot}) | {info['elapsed_s']}s")
        return info

    results = []
    # 1. Ablation: Top 5% / 15% / 30% / 50% of RAW-002 (de-rotated, 2x Bayer Drizzle)
    results.append(run_stack("raw002_top5_derot_2x", v2_by_q[:int(0.05 * len(v2_by_q))], scale=2, derot=True))
    results.append(run_stack("raw002_top15_derot_2x", v2_by_q[:int(0.15 * len(v2_by_q))], scale=2, derot=True))
    results.append(run_stack("raw002_top30_derot_2x", v2_by_q[:int(0.30 * len(v2_by_q))], scale=2, derot=True))
    results.append(run_stack("raw002_top50_derot_2x", v2_by_q[:int(0.50 * len(v2_by_q))], scale=2, derot=True))

    # 2. Ablation: NO de-rotation on RAW-002 top 15% (proves Alt-Az smear!)
    results.append(run_stack("raw002_top15_noderot_2x", v2_by_q[:int(0.15 * len(v2_by_q))], scale=2, derot=False))

    # 3. Ablation: 1x vs 2x Drizzle on combined top 20%
    all_t20 = all_by_q[:int(0.20 * len(all_by_q))]
    results.append(run_stack("all_top20_derot_2x", all_t20, scale=2, derot=True))
    results.append(run_stack("all_top20_derot_1x", all_t20, scale=1, derot=True))

    # 4. Ablation: Multi-point local alignment (MAP 7x7) on RAW-002 top 15% (2x Bayer Drizzle)
    tm = time.time()
    m_idxs = v2_by_q[:int(0.15 * len(v2_by_q))]
    m_ws = (np.clip(tbl["q_score"][m_idxs], 0.05, 1.0) ** 2).astype(np.float32)
    map_stk_gpu = map_stack_gpu(mm, tbl, m_idxs, shifts[m_idxs], rots[m_idxs], m_ws, scale=2, patch_n=7)
    save_fits("raw002_top15_map_2x.fits", cp.asnumpy(map_stk_gpu), {"NFRAMES": len(m_idxs), "SCALE": 2, "DEROT": 1, "MAP": 7})
    # Split-half FRC for MAP
    ma = cp.asnumpy(map_stack_gpu(mm, tbl, m_idxs[0::2], shifts[m_idxs[0::2]], rots[m_idxs[0::2]], m_ws[0::2], scale=2, patch_n=7)[1])
    mb = cp.asnumpy(map_stack_gpu(mm, tbl, m_idxs[1::2], shifts[m_idxs[1::2]], rots[m_idxs[1::2]], m_ws[1::2], scale=2, patch_n=7)[1])
    c = ma.shape[0] // 2
    hw_c = 560
    freqs, frc, cut143, cut05 = compute_frc(ma[c-hw_c:c+hw_c, c-hw_c:c+hw_c], mb[c-hw_c:c+hw_c, c-hw_c:c+hw_c])
    pix_arcsec = (206265.0 * 2.9e-3 / 160.0) / 2.0
    info_map = {
        "name": "raw002_top15_map_2x",
        "n_frames": int(len(m_idxs)),
        "scale": 2,
        "derot": True,
        "map": 7,
        "elapsed_s": round(time.time() - tm, 1),
        "frc_cut_0143_nyq": round(cut143, 4),
        "frc_cut_05_nyq": round(cut05, 4),
        "frc_res_0143_arcsec": round(2.0 * pix_arcsec / max(cut143, 1e-3), 2),
        "frc_res_05_arcsec": round(2.0 * pix_arcsec / max(cut05, 1e-3), 2),
    }
    np.savez(os.path.join(STACK_DIR, "frc_raw002_top15_map_2x.npz"), freqs=freqs, frc=frc, cut143=cut143, cut05=cut05, pix_arcsec=pix_arcsec)
    print(f"  [raw002_top15_map_2x] N={len(m_idxs)} | FRC(0.143)={cut143:.3f} Nyq ({info_map['frc_res_0143_arcsec']:.2f}\") | FRC(0.5)={cut05:.3f} Nyq ({info_map['frc_res_05_arcsec']:.2f}\") | {info_map['elapsed_s']}s")
    results.append(info_map)

    summary = {
        "ref_idx": ref_idx,
        "q_ref_deg": q_ref,
        "rot_verify": rot_info,
        "n_aligned_ok": int(ok_align.sum()),
        "n_raw002_ok": int(len(v2_ok)),
        "median_corr_peak": float(np.median(peaks[ok_align])),
        "shift_stats_raw002": {
            "dx_std": float(np.std(shifts[v2_ok, 0])),
            "dy_std": float(np.std(shifts[v2_ok, 1])),
            "dx_span": float(np.ptp(shifts[v2_ok, 0])),
            "dy_span": float(np.ptp(shifts[v2_ok, 1])),
        },
        "total_gpu_pipeline_s": round(time.time() - t0, 1),
        "ablation": results,
    }
    with open(os.path.join(STACK_DIR, "stack_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL GPU STACKS DONE in {summary['total_gpu_pipeline_s']}s!")


if __name__ == "__main__":
    main()
