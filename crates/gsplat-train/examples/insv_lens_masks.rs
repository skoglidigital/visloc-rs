//! Masks of what moves with a dual-fisheye camera and so sits still in
//! every frame (the helmet or pole it is mounted on, the operator's head),
//! one per lens, for `gsplat_photos --insv-lens-masks`.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features euroc --example insv_lens_masks -- \
//!     OUT_DIR FRAMES_DIR [--frames 60] [--still 40] [--min-radius 0.55] [--all-round] [--grow 6]
//! ```
//!
//! Takes `--frames` dual-fisheye frames (the two square lens images side by
//! side, as `gsplat_photos --insv` extracts them) spread evenly over
//! `FRAMES_DIR`, and per lens marks the pixels whose brightness hardly
//! changes over the walk while the camera moves (standard deviation under
//! `--still` grey levels, computed at 720 px a lens). Only pixels past
//! `--min-radius` of the image circle's radius count, and only in the lower
//! half of the circle, where a mount below the camera shows (`--all-round`:
//! anywhere); a plain ceiling varies about as little as a glossy helmet
//! reflecting it. Of those, the regions that reach the circle's rim are
//! kept (the mount enters the picture from the edge), with what they
//! enclose against the rim filled in (a helmet's glossy middle varies
//! more). The result is closed, cleared of specks and grown by `--grow`
//! pixels (at 720 px) over the edge blur. Writes
//! `OUT_DIR/front.png` and `OUT_DIR/back.png` (255 kept, 0 masked out, at the
//! lens image's size) and `front_preview.png` / `back_preview.png` with the
//! masked-out pixels tinted red, to look at before use. Make them once per
//! camera mount, like the lens calibration.

use std::path::{Path, PathBuf};

use rayon::prelude::*;

const WORK: u32 = 720;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (mut out, mut dir) = (None, None);
    let (mut count, mut still, mut min_radius, mut grow) = (60usize, 40.0f64, 0.55f64, 6i32);
    let mut all_round = false;
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--frames" => count = next()?.parse()?,
            "--still" => still = next()?.parse()?,
            "--min-radius" => min_radius = next()?.parse()?,
            "--grow" => grow = next()?.parse()?,
            "--all-round" => all_round = true,
            "-h" | "--help" => {
                println!(
                    "usage: insv_lens_masks OUT_DIR FRAMES_DIR [--frames 60] [--still 40] \
                     [--min-radius 0.55] [--all-round] [--grow 6]"
                );
                return Ok(());
            }
            _ if out.is_none() => out = Some(PathBuf::from(a)),
            _ if dir.is_none() => dir = Some(PathBuf::from(a)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let (Some(out), Some(dir)) = (out, dir) else {
        return Err("usage: insv_lens_masks OUT_DIR FRAMES_DIR (--help)".into());
    };
    let frames = spread(&dir, count)?;
    if frames.len() < 10 {
        return Err(format!("need at least 10 frames in {}", dir.display()).into());
    }
    let (w, h) = image::image_dimensions(&frames[0])?;
    if w.abs_diff(2 * h) as f64 > 0.01 * w as f64 {
        return Err(format!("{} is {w}x{h}, not two square lenses", frames[0].display()).into());
    }
    let n = (WORK * WORK) as usize;
    // Per lens: sum and sum of squares of each pixel's grey level.
    let zero = || vec![[0.0f64; 2]; 2 * n];
    let sums = frames
        .par_iter()
        .map(|p| -> Result<Vec<[f64; 2]>, String> {
            let img = image::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let grey = img.to_luma8();
            let mut acc = zero();
            for lens in 0..2u32 {
                let half = image::imageops::crop_imm(&grey, lens * h, 0, h, h).to_image();
                let half = image::imageops::resize(
                    &half,
                    WORK,
                    WORK,
                    image::imageops::FilterType::Triangle,
                );
                for (k, px) in half.pixels().enumerate() {
                    let v = px[0] as f64;
                    let a = &mut acc[lens as usize * n + k];
                    a[0] += v;
                    a[1] += v * v;
                }
            }
            Ok(acc)
        })
        .try_reduce(zero, |mut a, b| {
            a.iter_mut().zip(&b).for_each(|(x, y)| {
                x[0] += y[0];
                x[1] += y[1];
            });
            Ok(a)
        })?;
    std::fs::create_dir_all(&out)?;
    let half = WORK as f64 / 2.0;
    let radius = |k: usize| {
        let (x, y) = (
            (k as u32 % WORK) as f64 + 0.5,
            (k as u32 / WORK) as f64 + 0.5,
        );
        ((x - half).powi(2) + (y - half).powi(2)).sqrt() / half
    };
    let middle = image::open(&frames[frames.len() / 2])?.to_rgb8();
    let m = frames.len() as f64;
    for (lens, name) in ["front", "back"].iter().enumerate() {
        let std: Vec<f64> = (0..n)
            .map(|k| {
                let [s, s2] = sums[lens * n + k];
                (s2 / m - (s / m).powi(2)).max(0.0).sqrt()
            })
            .collect();
        let lower = |k: usize| all_round || k as u32 / WORK >= WORK / 2;
        let mut masked: Vec<bool> = (0..n)
            .map(|k| std[k] < still && lower(k) && (min_radius..1.0).contains(&radius(k)))
            .collect();
        // Close small holes, drop specks.
        masked = erode(&dilate(&masked, 3), 3);
        masked = dilate(&erode(&masked, 2), 2);
        // Keep what reaches the rim, then fill in what it encloses: all the
        // circle the centre cannot reach without crossing it.
        masked = touching_rim(&masked, &radius);
        let open = flood(&masked, (WORK / 2 * WORK + WORK / 2) as usize, &radius);
        masked = (0..n).map(|k| radius(k) < 1.0 && !open[k]).collect();
        masked = dilate(&masked, grow);
        let inside: Vec<usize> = (0..n).filter(|&k| radius(k) < 1.0).collect();
        let share = inside.iter().filter(|&&k| masked[k]).count() as f64 / inside.len() as f64;
        let mut stds: Vec<f64> = inside.iter().map(|&k| std[k]).collect();
        stds.sort_by(f64::total_cmp);
        let small = image::GrayImage::from_fn(WORK, WORK, |x, y| {
            image::Luma([if masked[(y * WORK + x) as usize] {
                0
            } else {
                255
            }])
        });
        image::imageops::resize(&small, h, h, image::imageops::FilterType::Nearest)
            .save(out.join(format!("{name}.png")))?;
        let lens_image = image::imageops::crop_imm(&middle, lens as u32 * h, 0, h, h).to_image();
        let mut preview = image::imageops::resize(
            &lens_image,
            WORK,
            WORK,
            image::imageops::FilterType::Triangle,
        );
        for (k, px) in preview.pixels_mut().enumerate() {
            if masked[k] {
                for (c, tint) in px.0.iter_mut().zip([255.0, 0.0, 0.0]) {
                    *c = (*c as f64 * 0.4 + tint * 0.6) as u8;
                }
            }
        }
        preview.save(out.join(format!("{name}_preview.png")))?;
        println!(
            "{name}: {:.1}% of the image circle masked out (median std {:.1} grey levels, {} frames)",
            100.0 * share,
            stds[stds.len() / 2],
            frames.len()
        );
    }
    Ok(())
}

/// `count` images of `dir` (sorted by name) spread evenly over it.
fn spread(dir: &Path, count: usize) -> Result<Vec<PathBuf>, std::io::Error> {
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
        })
        .collect();
    all.sort();
    if all.len() <= count {
        return Ok(all);
    }
    Ok((0..count)
        .map(|i| all[(i * (all.len() - 1)) / (count - 1).max(1)].clone())
        .collect())
}

/// The regions of `m` (4-connected) with a pixel at the image circle's rim.
fn touching_rim(m: &[bool], radius: &dyn Fn(usize) -> f64) -> Vec<bool> {
    let w = WORK as usize;
    let mut seen = vec![false; m.len()];
    let mut out = vec![false; m.len()];
    for start in 0..m.len() {
        if !m[start] || seen[start] {
            continue;
        }
        let (mut region, mut stack, mut rim) = (Vec::new(), vec![start], false);
        seen[start] = true;
        while let Some(k) = stack.pop() {
            region.push(k);
            rim |= radius(k) > 0.97;
            let (x, y) = (k % w, k / w);
            let around = [
                (x > 0).then(|| k - 1),
                (x + 1 < w).then(|| k + 1),
                (y > 0).then(|| k - w),
                (y + 1 < w).then(|| k + w),
            ];
            for j in around.into_iter().flatten() {
                if m[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        if rim {
            region.into_iter().for_each(|k| out[k] = true);
        }
    }
    out
}

/// The pixels inside the image circle reachable from `start` (4-connected)
/// without crossing `m`.
fn flood(m: &[bool], start: usize, radius: &dyn Fn(usize) -> f64) -> Vec<bool> {
    let w = WORK as usize;
    let mut reached = vec![false; m.len()];
    if m[start] {
        return reached;
    }
    let mut stack = vec![start];
    reached[start] = true;
    while let Some(k) = stack.pop() {
        let (x, y) = (k % w, k / w);
        let around = [
            (x > 0).then(|| k - 1),
            (x + 1 < w).then(|| k + 1),
            (y > 0).then(|| k - w),
            (y + 1 < w).then(|| k + w),
        ];
        for j in around.into_iter().flatten() {
            if !m[j] && !reached[j] && radius(j) < 1.0 {
                reached[j] = true;
                stack.push(j);
            }
        }
    }
    reached
}

/// `m` grown by a disc of radius `r` pixels.
fn dilate(m: &[bool], r: i32) -> Vec<bool> {
    let w = WORK as i32;
    let mut out = m.to_vec();
    for (k, _) in m.iter().enumerate().filter(|(_, &v)| v) {
        let (x, y) = (k as i32 % w, k as i32 / w);
        for dy in -r..=r {
            for dx in -r..=r {
                let (xx, yy) = (x + dx, y + dy);
                if dx * dx + dy * dy <= r * r && (0..w).contains(&xx) && (0..w).contains(&yy) {
                    out[(yy * w + xx) as usize] = true;
                }
            }
        }
    }
    out
}

/// `m` shrunk by a disc of radius `r` pixels.
fn erode(m: &[bool], r: i32) -> Vec<bool> {
    let inv: Vec<bool> = m.iter().map(|v| !v).collect();
    dilate(&inv, r).into_iter().map(|v| !v).collect()
}
