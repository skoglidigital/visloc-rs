//! Calibrates an Insta360's two lenses from a `gsplat_photos --insv` run
//! already made, without reconstructing again: what `--insv-calibrate` does
//! between its two reconstructions (`photos::calibrate_insv_lenses`,
//! docs/insta360_lens.md).
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features euroc --example insv_calibrate -- \
//!     RUN VIDEO OUT.txt [--insv-lenses LENSES.txt]
//! ```
//!
//! `RUN` is the run's output folder (`sparse/0`, `image_names.txt`, and
//! `imu_scale.txt` where its IMU scale was applied), `VIDEO` its `.insv` or
//! `.mp4`. `--insv-lenses` names the calibration the run's faces were cut
//! with, if any (else the factory model): the result is on the factory
//! model, that calibration included, as `--insv-calibrate` writes it.
//! Writes `OUT.txt`, which must not exist yet.

use std::path::PathBuf;

use visloc_gsplat_train::dual_fisheye::LensCalibration;
use visloc_gsplat_train::photos::{calibrate_insv_lenses, PhotoSfmConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (mut run, mut video, mut out, mut lenses) = (None, None, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--insv-lenses" => {
                lenses = Some(PathBuf::from(
                    args.next().ok_or("--insv-lenses needs a value")?,
                ))
            }
            "-h" | "--help" => {
                println!("usage: insv_calibrate RUN VIDEO OUT.txt [--insv-lenses LENSES.txt]");
                return Ok(());
            }
            _ if run.is_none() => run = Some(PathBuf::from(a)),
            _ if video.is_none() => video = Some(PathBuf::from(a)),
            _ if out.is_none() => out = Some(PathBuf::from(a)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let (Some(run), Some(video), Some(out)) = (run, video, out) else {
        return Err("usage: insv_calibrate RUN VIDEO OUT.txt (--help)".into());
    };
    if out.exists() {
        return Err(format!("{} exists already", out.display()).into());
    }
    let cfg = PhotoSfmConfig {
        insv: Some(video),
        insv_lenses: lenses
            .map(|p| -> Result<_, Box<dyn std::error::Error>> {
                let text = std::fs::read_to_string(&p)?;
                Ok(LensCalibration::from_text(&text)
                    .map_err(|e| format!("{}: {e}", p.display()))?)
            })
            .transpose()?,
        ..PhotoSfmConfig::default()
    };
    let cal = calibrate_insv_lenses(&run, &cfg, &mut |m: &str| println!("{m}"))?;
    std::fs::write(&out, cal.to_text())?;
    println!(
        "wrote {}: focal lengths x{:.6} / x{:.6}, the back lens's centre ({:.4}, {:.4}, {:.4})",
        out.display(),
        cal.focal_scales[0],
        cal.focal_scales[1],
        cal.back_centre.x,
        cal.back_centre.y,
        cal.back_centre.z
    );
    Ok(())
}
