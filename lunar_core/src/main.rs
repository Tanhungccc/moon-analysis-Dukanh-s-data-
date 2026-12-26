use std::env;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const FRAME_W: usize = 1080;
const FRAME_H: usize = 1920;
const FRAME_BYTES: usize = FRAME_W * FRAME_H;
const ROI_SIZE: usize = 704; // divisible by 16 for GPU FFT, even for GRBG parity

#[derive(Clone, Copy)]
struct FrameIndex {
    offset: u64,
    size: u32,
}

#[derive(Clone)]
struct FrameMetric {
    video_id: u8,
    frame_idx: usize,
    t_rel_s: f64,
    bg_g1: f64,
    bg_r: f64,
    bg_b: f64,
    bg_g2: f64,
    std_g1: f64,
    std_r: f64,
    std_b: f64,
    std_g2: f64,
    halo_left_g: f64,
    halo_right_g: f64,
    cx: f64,
    cy: f64,
    crop_x0: usize,
    crop_y0: usize,
    bbox_w: usize,
    bbox_h: usize,
    disk_area: usize,
    disk_mean_g: f64,
    disk_mean_r: f64,
    disk_mean_b: f64,
    disk_p99_g: f64,
    disk_max: u8,
    sat_count: usize,
    tenengrad_g: f64,
    lapvar_g: f64,
    hf_ratio_g: f64,
    limb_grad_mean: f64,
    limb_pos: [f64; 8],
    limb_grad: [f64; 8],
    sky_max_excess: i32,
    sky_max_x: usize,
    sky_max_y: usize,
    sky_outlier_cnt: usize,
    roi_valid: bool,
}

fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn u64_le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7],
    ])
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn read_opendml_index(path: &Path) -> Result<(Vec<FrameIndex>, f64), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut hdr = vec![0u8; 65536];
    let n = f.read(&mut hdr).map_err(|e| e.to_string())?;
    hdr.truncate(n);

    let avih = find_bytes(&hdr, b"avih").ok_or("missing avih")?;
    let us_per_frame = u32_le(&hdr, avih + 8) as f64;
    let fps = if us_per_frame > 0.0 {
        1_000_000.0 / us_per_frame
    } else {
        12.0
    };

    let indx = find_bytes(&hdr, b"indx").ok_or("missing indx super-index")?;
    let n_entries = u32_le(&hdr, indx + 12) as usize;

    let mut out = Vec::with_capacity(8000);
    for i in 0..n_entries {
        let off = indx + 32 + i * 16;
        let q_off = u64_le(&hdr, off);
        let dw_size = u32_le(&hdr, off + 8) as usize;
        f.seek(SeekFrom::Start(q_off)).map_err(|e| e.to_string())?;
        let mut ix = vec![0u8; dw_size];
        f.read_exact(&mut ix).map_err(|e| e.to_string())?;
        let in_entries = u32_le(&ix, 12) as usize;
        let base_off = u64_le(&ix, 20);
        for j in 0..in_entries {
            let eoff = 32 + j * 8;
            let rel = u32_le(&ix, eoff) as u64;
            let sz = u32_le(&ix, eoff + 4) & 0x7FFF_FFFF;
            out.push(FrameIndex {
                offset: base_off + rel,
                size: sz,
            });
        }
    }
    Ok((out, fps))
}

fn channel_mean_std_hist(frame: &[u8], y0: usize, y1: usize, py: usize, px: usize) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut cnt = 0usize;
    let mut y = (y0 & !1) + py;
    while y < y1 {
        let row = y * FRAME_W;
        let mut x = px;
        while x < FRAME_W {
            let v = frame[row + x] as f64;
            sum += v;
            sum2 += v * v;
            cnt += 1;
            x += 2;
        }
        y += 2;
    }
    if cnt == 0 {
        return (0.0, 0.0);
    }
    let m = sum / cnt as f64;
    let var = (sum2 / cnt as f64 - m * m).max(0.0);
    (m, var.sqrt())
}

fn analyze_frame(video_id: u8, frame_idx: usize, t_rel_s: f64, frame: &[u8], roi_out: &mut [u8]) -> FrameMetric {
    // 1. Per-channel sky pedestal from top/bottom strips (far from Moon)
    let (m00_t, s00_t) = channel_mean_std_hist(frame, 0, 260, 0, 0);
    let (m01_t, s01_t) = channel_mean_std_hist(frame, 0, 260, 0, 1);
    let (m10_t, s10_t) = channel_mean_std_hist(frame, 0, 260, 1, 0);
    let (m11_t, s11_t) = channel_mean_std_hist(frame, 0, 260, 1, 1);

    let (m00_b, s00_b) = channel_mean_std_hist(frame, 1660, 1920, 0, 0);
    let (m01_b, s01_b) = channel_mean_std_hist(frame, 1660, 1920, 0, 1);
    let (m10_b, s10_b) = channel_mean_std_hist(frame, 1660, 1920, 1, 0);
    let (m11_b, s11_b) = channel_mean_std_hist(frame, 1660, 1920, 1, 1);

    // Choose lower-mean strip if Moon ever drifts near top/bottom
    let (bg_g1, std_g1) = if m00_t <= m00_b { (m00_t, s00_t) } else { (m00_b, s00_b) };
    let (bg_r, std_r)   = if m01_t <= m01_b { (m01_t, s01_t) } else { (m01_b, s01_b) };
    let (bg_b, std_b)   = if m10_t <= m10_b { (m10_t, s10_t) } else { (m10_b, s10_b) };
    let (bg_g2, std_g2) = if m11_t <= m11_b { (m11_t, s11_t) } else { (m11_b, s11_b) };
    let bg = [[bg_g1, bg_r], [bg_b, bg_g2]];

    // Scattered-light halo in left/right strips near Moon latitude
    let mut hl_sum = 0.0;
    let mut hl_cnt = 0usize;
    let mut hr_sum = 0.0;
    let mut hr_cnt = 0usize;
    for y in (700..1220).step_by(2) {
        let row = y * FRAME_W;
        for x in (0..140).step_by(2) {
            hl_sum += frame[row + x] as f64;
            hl_cnt += 1;
        }
        for x in (940..1080).step_by(2) {
            hr_sum += frame[row + x] as f64;
            hr_cnt += 1;
        }
    }
    let halo_left_g = hl_sum / hl_cnt as f64 - bg_g1;
    let halo_right_g = hr_sum / hr_cnt as f64 - bg_g1;

    // 2. Moon disk detection (G1 half-res, fast & Bayer-clean), centroid, bbox, photometry
    let thresh = 14.0;
    let mut sum_w = 0.0;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut min_x = FRAME_W;
    let mut max_x = 0usize;
    let mut min_y = FRAME_H;
    let mut max_y = 0usize;
    let mut disk_area = 0usize;
    let mut sum_g = 0.0;
    let mut sum_r = 0.0;
    let mut sum_b = 0.0;
    let mut disk_max = 0u8;
    let mut sat_count = 0usize;
    let mut g_hist = [0u32; 256];

    for y in (0..FRAME_H).step_by(2) {
        let r0 = y * FRAME_W;
        let r1 = (y + 1) * FRAME_W;
        for x in (0..FRAME_W).step_by(2) {
            let g1 = frame[r0 + x];
            let r  = frame[r0 + x + 1];
            let b  = frame[r1 + x];
            let g2 = frame[r1 + x + 1];
            if g1 == 255 || r == 255 || b == 255 || g2 == 255 {
                sat_count += 1;
            }
            let mx = g1.max(r).max(b).max(g2);
            if mx > disk_max {
                disk_max = mx;
            }
            let vg = 0.5 * ((g1 as f64 - bg_g1) + (g2 as f64 - bg_g2));
            if vg > thresh {
                sum_w += vg;
                sum_x += vg * (x as f64 + 0.5);
                sum_y += vg * (y as f64 + 0.5);
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
                disk_area += 1;
                sum_g += vg;
                sum_r += r as f64 - bg_r;
                sum_b += b as f64 - bg_b;
                g_hist[g1 as usize] += 1;
            }
        }
    }

    let (cx, cy, bbox_w, bbox_h) = if sum_w > 1.0 {
        (sum_x / sum_w, sum_y / sum_w, max_x.saturating_sub(min_x), max_y.saturating_sub(min_y))
    } else {
        (FRAME_W as f64 * 0.5, FRAME_H as f64 * 0.5, 0, 0)
    };

    // p99 of G1 on disk
    let mut disk_p99_g = 0.0;
    if disk_area > 0 {
        let target = (disk_area as f64 * 0.99) as u32;
        let mut cum = 0u32;
        for v in 0..256 {
            cum += g_hist[v];
            if cum >= target {
                disk_p99_g = v as f64 - bg_g1;
                break;
            }
        }
    }
    let disk_mean_g = if disk_area > 0 { sum_g / disk_area as f64 } else { 0.0 };
    let disk_mean_r = if disk_area > 0 { sum_r / disk_area as f64 } else { 0.0 };
    let disk_mean_b = if disk_area > 0 { sum_b / disk_area as f64 } else { 0.0 };

    // 3. Even-aligned crop ROI (704x704) centered on Moon centroid (preserves GRBG!)
    let half = ROI_SIZE / 2;
    let mut x0 = (cx.round() as isize - half as isize)
        .clamp(0, (FRAME_W - ROI_SIZE) as isize) as usize;
    let mut y0 = (cy.round() as isize - half as isize)
        .clamp(0, (FRAME_H - ROI_SIZE) as isize) as usize;
    x0 &= !1;
    y0 &= !1;
    let roi_valid = disk_area > 40_000
        && min_x >= x0 + 16
        && max_x + 16 <= x0 + ROI_SIZE
        && min_y >= y0 + 16
        && max_y + 16 <= y0 + ROI_SIZE;

    for ry in 0..ROI_SIZE {
        let src = (y0 + ry) * FRAME_W + x0;
        let dst = ry * ROI_SIZE;
        roi_out[dst..dst + ROI_SIZE].copy_from_slice(&frame[src..src + ROI_SIZE]);
    }

    // 4. Green half-res (352x352) sharpness metrics (zero Bayer artifact!)
    let hw = ROI_SIZE / 2;
    let mut g_img = vec![0.0f32; hw * hw];
    for hy in 0..hw {
        let r0 = (hy * 2) * ROI_SIZE;
        let r1 = (hy * 2 + 1) * ROI_SIZE;
        for hx in 0..hw {
            let g1 = roi_out[r0 + hx * 2] as f32 - bg_g1 as f32;
            let g2 = roi_out[r1 + hx * 2 + 1] as f32 - bg_g2 as f32;
            g_img[hy * hw + hx] = 0.5 * (g1 + g2);
        }
    }

    // Compute Tenengrad, Laplacian variance, and fine/coarse gradient ratio inside disk
    let mut ten_sum = 0.0f64;
    let mut lap_sum = 0.0f64;
    let mut lap_sum2 = 0.0f64;
    let mut hf_num = 0.0f64;
    let mut hf_den = 0.0f64;
    let mut scnt = 0usize;
    let disk_thr = 16.0f32;

    for y in 4..(hw - 4) {
        let r = y * hw;
        for x in 4..(hw - 4) {
            let c = g_img[r + x];
            if c <= disk_thr {
                continue;
            }
            // Only measure well inside disk (or on strong features including crater rims)
            let gx = (g_img[r - hw + x + 1] + 2.0 * g_img[r + x + 1] + g_img[r + hw + x + 1])
                   - (g_img[r - hw + x - 1] + 2.0 * g_img[r + x - 1] + g_img[r + hw + x - 1]);
            let gy = (g_img[r + hw + x - 1] + 2.0 * g_img[r + hw + x] + g_img[r + hw + x + 1])
                   - (g_img[r - hw + x - 1] + 2.0 * g_img[r - hw + x] + g_img[r - hw + x + 1]);
            let t = (gx as f64) * (gx as f64) + (gy as f64) * (gy as f64);
            ten_sum += t;

            let lap = (g_img[r - hw + x] + g_img[r + hw + x] + g_img[r + x - 1] + g_img[r + x + 1] - 4.0 * c) as f64;
            lap_sum += lap;
            lap_sum2 += lap * lap;

            let dx1 = (g_img[r + x + 1] - g_img[r + x - 1]) as f64;
            let dy1 = (g_img[r + hw + x] - g_img[r - hw + x]) as f64;
            let dx3 = (g_img[r + x + 3] - g_img[r + x - 3]) as f64;
            let dy3 = (g_img[(y + 3) * hw + x] - g_img[(y - 3) * hw + x]) as f64;
            hf_num += dx1 * dx1 + dy1 * dy1;
            hf_den += dx3 * dx3 + dy3 * dy3;
            scnt += 1;
        }
    }
    let tenengrad_g = if scnt > 0 { ten_sum / scnt as f64 } else { 0.0 };
    let lapvar_g = if scnt > 0 {
        let lm = lap_sum / scnt as f64;
        (lap_sum2 / scnt as f64 - lm * lm).max(0.0)
    } else {
        0.0
    };
    let hf_ratio_g = if hf_den > 1.0 { hf_num / hf_den } else { 0.0 };

    // 5. 8-azimuth lunar limb position & edge slope (for limb differential motion -> Fried r0!)
    let hcx = (cx - x0 as f64) * 0.5;
    let hcy = (cy - y0 as f64) * 0.5;
    let mut limb_pos = [0.0f64; 8];
    let mut limb_grad = [0.0f64; 8];
    let mut limb_grad_sum = 0.0;
    let mut limb_valid = 0usize;
    for a in 0..8 {
        let ang = (a as f64) * std::f64::consts::FRAC_PI_4;
        let ca = ang.cos();
        let sa = ang.sin();
        // Scan radius 110..158 in half-res px (= 220..316 full-res px; true radius ~135.5 half-res px)
        let mut best_g = 0.0f64;
        let mut best_r = 0.0f64;
        let r_start = 105;
        let r_end = 158;
        let sample = |rf: f64| -> f64 {
            let fx = hcx + rf * ca;
            let fy = hcy + rf * sa;
            if fx < 1.0 || fy < 1.0 || fx >= (hw - 2) as f64 || fy >= (hw - 2) as f64 {
                return 0.0;
            }
            let xi = fx.floor() as usize;
            let yi = fy.floor() as usize;
            let tx = fx - xi as f64;
            let ty = fy - yi as f64;
            let v00 = g_img[yi * hw + xi] as f64;
            let v10 = g_img[yi * hw + xi + 1] as f64;
            let v01 = g_img[(yi + 1) * hw + xi] as f64;
            let v11 = g_img[(yi + 1) * hw + xi + 1] as f64;
            (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
        };
        let mut prev_g = 0.0f64;
        let mut grads = vec![0.0f64; (r_end - r_start) * 2 + 1];
        for k in 0..grads.len() {
            let rf = r_start as f64 + 0.5 * k as f64;
            let g_in = sample(rf - 0.5);
            let g_out = sample(rf + 0.5);
            let dg = (g_in - g_out).max(0.0); // positive going outward across bright limb
            grads[k] = dg;
            if dg > best_g {
                best_g = dg;
                best_r = rf;
            }
            let _ = prev_g;
            prev_g = dg;
        }
        // Parabolic sub-pixel refinement of limb crossing radius
        let idx = ((best_r - r_start as f64) * 2.0).round() as usize;
        if idx > 0 && idx + 1 < grads.len() {
            let g0 = grads[idx - 1];
            let g1 = grads[idx];
            let g2 = grads[idx + 1];
            let denom = g0 - 2.0 * g1 + g2;
            if denom.abs() > 1e-6 {
                let d = (0.5 * (g0 - g2) / denom).clamp(-0.5, 0.5);
                best_r += d * 0.5;
            }
        }
        limb_pos[a] = best_r * 2.0; // convert back to full-res pixels
        limb_grad[a] = best_g;
        if best_g > 6.0 {
            limb_grad_sum += best_g;
            limb_valid += 1;
        }
    }
    let limb_grad_mean = if limb_valid > 0 {
        limb_grad_sum / limb_valid as f64
    } else {
        0.0
    };

    // 6. Fast outer-sky / dark-limb extreme outlier scan (possible satellite/cosmic/impact flash)
    let r_excl2 = 292.0 * 292.0; // slightly outside bright Moon radius (~271 px)
    let mut sky_max_excess = -1000i32;
    let mut sky_max_x = 0usize;
    let mut sky_max_y = 0usize;
    let mut sky_outlier_cnt = 0usize;
    for y in 0..FRAME_H {
        let dy = y as f64 - cy;
        let dy2 = dy * dy;
        let row = y * FRAME_W;
        let py = y & 1;
        for x in 0..FRAME_W {
            let dx = x as f64 - cx;
            if dx * dx + dy2 <= r_excl2 {
                continue;
            }
            let ex = frame[row + x] as i32 - bg[py][x & 1].round() as i32;
            if ex > sky_max_excess {
                sky_max_excess = ex;
                sky_max_x = x;
                sky_max_y = y;
            }
            if ex > 20 {
                sky_outlier_cnt += 1;
            }
        }
    }

    FrameMetric {
        video_id,
        frame_idx,
        t_rel_s,
        bg_g1,
        bg_r,
        bg_b,
        bg_g2,
        std_g1,
        std_r,
        std_b,
        std_g2,
        halo_left_g,
        halo_right_g,
        cx,
        cy,
        crop_x0: x0,
        crop_y0: y0,
        bbox_w,
        bbox_h,
        disk_area,
        disk_mean_g,
        disk_mean_r,
        disk_mean_b,
        disk_p99_g,
        disk_max,
        sat_count,
        tenengrad_g,
        lapvar_g,
        hf_ratio_g,
        limb_grad_mean,
        limb_pos,
        limb_grad,
        sky_max_excess,
        sky_max_x,
        sky_max_y,
        sky_outlier_cnt,
        roi_valid,
    }
}

fn cmd_scan(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("usage: scan <avi1> <avi2> <out_dir> [threads]".into());
    }
    let avi1 = Path::new(&args[0]);
    let avi2 = Path::new(&args[1]);
    let out_dir = Path::new(&args[2]);
    let n_threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12);
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    let (idx1, fps1) = read_opendml_index(avi1)?;
    let (idx2, fps2) = read_opendml_index(avi2)?;
    eprintln!(
        "Indexed RAW-001: {} frames @ {:.4} fps | RAW-002: {} frames @ {:.4} fps ({:.2}s)",
        idx1.len(), fps1, idx2.len(), fps2, t0.elapsed().as_secs_f64()
    );

    let total = idx1.len() + idx2.len();
    let roi_path = out_dir.join("rois_raw8.bin");
    let roi_file = File::create(&roi_path).map_err(|e| e.to_string())?;
    let total_roi_bytes = (total as u64) * (ROI_SIZE * ROI_SIZE) as u64;
    roi_file.set_len(total_roi_bytes).map_err(|e| e.to_string())?;
    drop(roi_file);

    let metrics: Mutex<Vec<Option<FrameMetric>>> = Mutex::new(vec![None; total]);
    let batch = 64usize;

    let process_video = |video_id: u8, path: &Path, idxs: &[FrameIndex], fps: f64, global_offset: usize, t_start: f64| -> Result<(), String> {
        let next_i = Mutex::new(0usize);
        let err_slot: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                s.spawn(|| {
                    let mut rf = match File::open(path) {
                        Ok(f) => f,
                        Err(e) => { *err_slot.lock().unwrap() = Some(e.to_string()); return; }
                    };
                    let mut wf = match std::fs::OpenOptions::new().write(true).open(&roi_path) {
                        Ok(f) => f,
                        Err(e) => { *err_slot.lock().unwrap() = Some(e.to_string()); return; }
                    };
                    let mut raw_buf = vec![0u8; FRAME_BYTES];
                    let mut roi_buf = vec![0u8; ROI_SIZE * ROI_SIZE];
                    loop {
                        let start = {
                            let mut ni = next_i.lock().unwrap();
                            if *ni >= idxs.len() { break; }
                            let st = *ni;
                            *ni = (*ni + batch).min(idxs.len());
                            st
                        };
                        let end = (start + batch).min(idxs.len());
                        let mut local = Vec::with_capacity(end - start);
                        for k in start..end {
                            let fi = idxs[k];
                            if fi.size as usize != FRAME_BYTES {
                                *err_slot.lock().unwrap() = Some(format!("unexpected frame size {} at {}", fi.size, k));
                                return;
                            }
                            if let Err(e) = rf.seek(SeekFrom::Start(fi.offset)).and_then(|_| rf.read_exact(&mut raw_buf)) {
                                *err_slot.lock().unwrap() = Some(e.to_string());
                                return;
                            }
                            let t_rel = t_start + (k as f64) / fps;
                            let m = analyze_frame(video_id, k, t_rel, &raw_buf, &mut roi_buf);
                            let dst_off = ((global_offset + k) as u64) * (ROI_SIZE * ROI_SIZE) as u64;
                            if let Err(e) = wf.seek(SeekFrom::Start(dst_off)).and_then(|_| wf.write_all(&roi_buf)) {
                                *err_slot.lock().unwrap() = Some(e.to_string());
                                return;
                            }
                            local.push((global_offset + k, m));
                        }
                        {
                            let mut guard = metrics.lock().unwrap();
                            for (gi, m) in local {
                                guard[gi] = Some(m);
                            }
                        }
                        if end % 1024 < batch {
                            eprintln!("  [RAW-{:03}] {}/{} ({:.1}s)", video_id, end, idxs.len(), t0.elapsed().as_secs_f64());
                        }
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        Ok(())
    };

    // RAW-001 DATE-OBS: 15:31:44.268240Z; RAW-002 DATE-OBS: 15:34:06.711796Z => offset = 142.443556 s
    process_video(1, avi1, &idx1, fps1, 0, 0.0)?;
    process_video(2, avi2, &idx2, fps2, idx1.len(), 142.443556)?;

    let csv_path = out_dir.join("frame_metrics.csv");
    let mut cw = BufWriter::new(File::create(&csv_path).map_err(|e| e.to_string())?);
    writeln!(
        cw,
        "global_idx,video_id,frame_idx,t_rel_s,bg_g1,bg_r,bg_b,bg_g2,std_g1,std_r,std_b,std_g2,halo_left_g,halo_right_g,cx,cy,crop_x0,crop_y0,bbox_w,bbox_h,disk_area,disk_mean_g,disk_mean_r,disk_mean_b,disk_p99_g,disk_max,sat_count,tenengrad_g,lapvar_g,hf_ratio_g,limb_grad_mean,limb_pos0,limb_pos1,limb_pos2,limb_pos3,limb_pos4,limb_pos5,limb_pos6,limb_pos7,limb_grad0,limb_grad1,limb_grad2,limb_grad3,limb_grad4,limb_grad5,limb_grad6,limb_grad7,sky_max_excess,sky_max_x,sky_max_y,sky_outlier_cnt,roi_valid"
    ).map_err(|e| e.to_string())?;

    let list = metrics.into_inner().unwrap();
    let mut valid_cnt = 0usize;
    for (gi, opt) in list.into_iter().enumerate() {
        let m = opt.ok_or_else(|| format!("missing metric {}", gi))?;
        if m.roi_valid { valid_cnt += 1; }
        writeln!(
            cw,
            "{},{},{},{:.6},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3},{},{},{},{},{},{:.4},{:.4},{:.4},{:.2},{},{},{:.4},{:.4},{:.6},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{}",
            gi, m.video_id, m.frame_idx, m.t_rel_s,
            m.bg_g1, m.bg_r, m.bg_b, m.bg_g2,
            m.std_g1, m.std_r, m.std_b, m.std_g2,
            m.halo_left_g, m.halo_right_g,
            m.cx, m.cy, m.crop_x0, m.crop_y0, m.bbox_w, m.bbox_h,
            m.disk_area, m.disk_mean_g, m.disk_mean_r, m.disk_mean_b, m.disk_p99_g, m.disk_max, m.sat_count,
            m.tenengrad_g, m.lapvar_g, m.hf_ratio_g, m.limb_grad_mean,
            m.limb_pos[0], m.limb_pos[1], m.limb_pos[2], m.limb_pos[3],
            m.limb_pos[4], m.limb_pos[5], m.limb_pos[6], m.limb_pos[7],
            m.limb_grad[0], m.limb_grad[1], m.limb_grad[2], m.limb_grad[3],
            m.limb_grad[4], m.limb_grad[5], m.limb_grad[6], m.limb_grad[7],
            m.sky_max_excess, m.sky_max_x, m.sky_max_y, m.sky_outlier_cnt,
            if m.roi_valid { 1 } else { 0 }
        ).map_err(|e| e.to_string())?;
    }
    cw.flush().map_err(|e| e.to_string())?;

    eprintln!(
        "DONE: {} frames scanned ({} roi_valid) in {:.2}s | ROI cube = {:.2} GB -> {}",
        total, valid_cnt, t0.elapsed().as_secs_f64(),
        total_roi_bytes as f64 / 1e9, roi_path.display()
    );
    Ok(())
}

fn write_ser_header(w: &mut BufWriter<File>, width: u32, height: u32, color_id: u32, pixel_depth: u32, frame_count: u32, observer: &str, instrument: &str, telescope: &str) -> Result<(), String> {
    let mut hdr = vec![0u8; 178];
    hdr[0..14].copy_from_slice(b"LUCAM-RECORDER");
    hdr[14..18].copy_from_slice(&0u32.to_le_bytes()); // LuID
    hdr[18..22].copy_from_slice(&color_id.to_le_bytes());
    hdr[22..26].copy_from_slice(&1u32.to_le_bytes()); // LittleEndian (1=LE in SER spec)
    hdr[26..30].copy_from_slice(&width.to_le_bytes());
    hdr[30..34].copy_from_slice(&height.to_le_bytes());
    hdr[34..38].copy_from_slice(&pixel_depth.to_le_bytes());
    hdr[38..42].copy_from_slice(&frame_count.to_le_bytes());
    let copy_str = |dst: &mut [u8], s: &str| {
        let b = s.as_bytes();
        let n = b.len().min(dst.len());
        dst[..n].copy_from_slice(&b[..n]);
    };
    copy_str(&mut hdr[42..82], observer);
    copy_str(&mut hdr[82..122], instrument);
    copy_str(&mut hdr[122..162], telescope);
    // DateTime & DateTime_UTC = 0 (optional, or 2026-12-25T15:34:06Z in 100ns ticks since 0001-01-01)
    let ticks_2026_12_25_153406: i64 = 639338096460000000i64;
    hdr[162..170].copy_from_slice(&ticks_2026_12_25_153406.to_le_bytes());
    hdr[170..178].copy_from_slice(&ticks_2026_12_25_153406.to_le_bytes());
    w.write_all(&hdr).map_err(|e| e.to_string())
}

// Convert a GRBG RAW8 ROI frame -> de-rotated, shifted, background-subtracted 8-bit RGB SER frame (or raw GRBG SER).
// Uses fast bilinear Malvar-style simple demosaic followed by inverse rotation/translation around ROI center.
fn cmd_export_ser(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("usage: export-ser <rois_raw8.bin> <manifest.csv> <out.ser>".into());
    }
    let roi_path = Path::new(&args[0]);
    let manifest_path = Path::new(&args[1]);
    let out_path = Path::new(&args[2]);

    // manifest.csv: global_idx,dx,dy,rot_deg,bg_g1,bg_r,bg_b,bg_g2
    let mtext = std::fs::read_to_string(manifest_path).map_err(|e| e.to_string())?;
    let mut rows: Vec<(usize, f64, f64, f64, f64, f64, f64, f64)> = Vec::new();
    for line in mtext.lines().skip(1) {
        let line = line.trim();
        if line.is_empty() { continue; }
        let p: Vec<&str> = line.split(',').collect();
        if p.len() < 8 { continue; }
        rows.push((
            p[0].parse().map_err(|e: std::num::ParseIntError| e.to_string())?,
            p[1].parse().map_err(|e: std::num::ParseFloatError| e.to_string())?,
            p[2].parse().map_err(|e: std::num::ParseFloatError| e.to_string())?,
            p[3].parse().map_err(|e: std::num::ParseFloatError| e.to_string())?,
            p[4].parse().map_err(|e: std::num::ParseFloatError| e.to_string())?,
            p[5].parse().map_err(|e: std::num::ParseFloatError| e.to_string())?,
            p[6].parse().map_err(|e: std::num::ParseFloatError| e.to_string())?,
            p[7].parse().map_err(|e: std::num::ParseFloatError| e.to_string())?,
        ));
    }

    let t0 = Instant::now();
    let mut rf = File::open(roi_path).map_err(|e| e.to_string())?;
    let mut wf = BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_path).map_err(|e| e.to_string())?);
    // ColorID = 100 (RGB), 8-bit/channel (3 bytes/px) -> compact & directly readable by AutoStakkert! 4 / AstroSurface / Siril
    write_ser_header(&mut wf, ROI_SIZE as u32, ROI_SIZE as u32, 100, 8, rows.len() as u32, "Lunar20261225", "IMX585_GRBG", "Seestar_S30_Pro_Derot")?;

    let w = ROI_SIZE;
    let h = ROI_SIZE;
    let cx = (w as f64) * 0.5;
    let cy = (h as f64) * 0.5;
    let mut raw = vec![0u8; w * h];
    let mut rgb_src = vec![0.0f32; w * h * 3];
    let mut rgb_out = vec![0u8; w * h * 3];
    let n_pix = w * h;

    for (count, &(gi, dx, dy, rot_deg, bg_g1, bg_r, bg_b, bg_g2)) in rows.iter().enumerate() {
        let off = (gi as u64) * (n_pix as u64);
        rf.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        rf.read_exact(&mut raw).map_err(|e| e.to_string())?;

        // Fast bilinear demosaic of GRBG with exact per-channel pedestal subtraction
        let bg = [[bg_g1 as f32, bg_r as f32], [bg_b as f32, bg_g2 as f32]];
        let val = |y: usize, x: usize| -> f32 {
            (raw[y * w + x] as f32 - bg[y & 1][x & 1]).max(0.0)
        };
        for y in 0..h {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let (r, g, b) = match (y & 1, x & 1) {
                    (0, 0) => (
                        0.5 * (val(y, xm) + val(y, xp)),
                        val(y, x),
                        0.5 * (val(ym, x) + val(yp, x)),
                    ),
                    (0, 1) => (
                        val(y, x),
                        0.25 * (val(ym, x) + val(yp, x) + val(y, xm) + val(y, xp)),
                        0.25 * (val(ym, xm) + val(ym, xp) + val(yp, xm) + val(yp, xp)),
                    ),
                    (1, 0) => (
                        0.25 * (val(ym, xm) + val(ym, xp) + val(yp, xm) + val(yp, xp)),
                        0.25 * (val(ym, x) + val(yp, x) + val(y, xm) + val(y, xp)),
                        val(y, x),
                    ),
                    _ => (
                        0.5 * (val(ym, x) + val(yp, x)),
                        val(y, x),
                        0.5 * (val(y, xm) + val(y, xp)),
                    ),
                };
                let o = (y * w + x) * 3;
                rgb_src[o] = r;
                rgb_src[o + 1] = g;
                rgb_src[o + 2] = b;
            }
        }

        // Exact inverse of (rx = co*xrel + si*yrel + dx, ry = -si*xrel + co*yrel + dy)
        // matches GPU cp_ndi.rotate(img, rot_deg) + shift(dy, dx)!
        let rad = rot_deg.to_radians();
        let co = rad.cos();
        let si = rad.sin();
        for oy in 0..h {
            let yrel = oy as f64 - cy - dy;
            for ox in 0..w {
                let xrel = ox as f64 - cx - dx;
                let sx = cx + co * xrel - si * yrel;
                let sy = cy + si * xrel + co * yrel;
                let o = (oy * w + ox) * 3;
                if sx >= 0.0 && sy >= 0.0 && sx < (w - 1) as f64 && sy < (h - 1) as f64 {
                    let xi = sx.floor() as usize;
                    let yi = sy.floor() as usize;
                    let fx = (sx - xi as f64) as f32;
                    let fy = (sy - yi as f64) as f32;
                    let i00 = (yi * w + xi) * 3;
                    let i10 = i00 + 3;
                    let i01 = i00 + w * 3;
                    let i11 = i01 + 3;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    for c in 0..3 {
                        let v = w00 * rgb_src[i00 + c] + w10 * rgb_src[i10 + c] + w01 * rgb_src[i01 + c] + w11 * rgb_src[i11 + c];
                        rgb_out[o + c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                } else {
                    rgb_out[o] = 0;
                    rgb_out[o + 1] = 0;
                    rgb_out[o + 2] = 0;
                }
            }
        }
        wf.write_all(&rgb_out).map_err(|e| e.to_string())?;
        if (count + 1) % 500 == 0 || count + 1 == rows.len() {
            eprintln!("  [SER] {}/{} ({:.1}s)", count + 1, rows.len(), t0.elapsed().as_secs_f64());
        }
    }
    wf.flush().map_err(|e| e.to_string())?;
    let sz = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    eprintln!("DONE SER: {} frames, {:.2} GB -> {}", rows.len(), sz as f64 / 1e9, out_path.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: lunar_core <scan|export-ser> ...");
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "scan" => cmd_scan(&args[2..]),
        "export-ser" => cmd_export_ser(&args[2..]),
        other => Err(format!("unknown subcommand: {}", other)),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {}", e);
        std::process::exit(1);
    }
}
