//! A folder of photos -> trained splat -> mesh, in one command.
//!
//! ```text
//! cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
//!     (--images <folder> | --insv VIDEO.insv) --out <work dir> [--steps 30000] [--max-size 1600] [--focal PX] \
//!     [--principal-point CX,CY] [--camera "MODEL W H PARAMS..."] \
//!     [--back-images <folder> --back-camera "MODEL W H PARAMS..." [--back-camera-mask MASK.png]] \
//!     [--no-mesh] [--normal-weight 0.005] [--appearance] [--exhaustive-max 300] [--window 20]
//!     [--retrieval 30] [--max-keypoints 8192] [--sift-opt key=value ...] [--match-f32 | --match-u8] [--mask-black 12] \
//!     [--max-angle 100] [--stream-images] [--sift-threads N] [--masks <folder>] [--camera-mask MASK.png] [--flip-mask]
//!     [--cpu] [--cpu-sift] [--no-complete-model] [--gpu-ba] [--equirect [--equirect-independent-faces | --equirect-native]]
//!     [--frame-step 10] [--insv-calibrate] [--insv-lenses lenses.txt | --insv-lens-dir DIR] [--insv-lens-masks FRONT.png BACK.png] [--window-cross-lens] [--imu FILE [--imu-frame-times CSV] [--imu-max-gap S] [--imu-frame-period S]]
//! ```
//!
//! `--masks` keeps SIFT keypoints off the masked-out pixels of per-image PNG
//! masks (COLMAP's `mask_path`; zero = masked out) and leaves them out of
//! the training loss too. `--camera-mask` does the same with one mask for
//! every photo (COLMAP's `camera_mask_path`), for what moves with the
//! camera: a tripod, a monopod, a car's bonnet.
//!
//! SIFT runs on the GPU (`visloc_sift_gpu::VlfeatSiftGpu`, an f32 port of
//! the CPU extractor) unless `--cpu-sift` or `--cpu`; `--cpu` also matches
//! on the CPU. The mapper extends its largest model with the images it left
//! out (its `complete_largest_model`) unless `--no-complete-model`.
//! `--gpu-ba` also solves the mapper's large bundle adjustments on the GPU
//! (docs/gpu_bundle_adjustment.md). `--equirect` takes 2:1 equirectangular
//! (360°) panoramas: each is cut into six 90° cube faces, at most
//! `--max-size` square, which are reconstructed and trained on as pinhole
//! images (`--window` then counts panoramas). The six faces of a panorama
//! are solved as one rig with one centre, unless
//! `--equirect-independent-faces`. `--equirect-native` runs SfM on the
//! panoramas themselves as equirectangular cameras instead, and poses the
//! faces for training from them. Without `--equirect`, a folder of
//! panoramas gets a warning: the pinhole model cannot fit them.
//! `--insv` takes an Insta360's dual-fisheye frames instead (both lenses
//! side by side, e.g. ffmpeg's `hstack` of the video's two streams): each
//! lens is cut into five 90° faces with the lens calibration in the video's
//! metadata, a frame's ten faces solved as one rig, and the video's IMU
//! scales the model to metres (docs/photos_to_splat.md). Without
//! `--images`, every `--frame-step`-th frame is cut from the video with
//! ffmpeg into `<out>/frames` (kept and reused by later runs).
//! `--insv-calibrate` reconstructs first into `<out>/calibration`, from
//! which both lenses' optical centres and focal lengths are calibrated,
//! and again from the faces cut with that calibration
//! (`<out>/calibration-2`, ...) until the focal lengths change by less
//! than 0.05 % or `--insv-calibrate-passes` (4) runs are made; the result
//! (`<out>/lenses.txt`) then cuts the faces of the final run.
//! `--insv-lenses` takes such a `lenses.txt` instead.
//! `--insv-lens-dir` keeps one per camera and video resolution: a run
//! takes its camera's from there, and `--insv-calibrate` adds it there
//! (docs/insta360_lens.md).
//!
//! SfM from `visloc_gsplat_train::photos` (EXIF focal, SIFT, GPU matching,
//! the COLMAP-port mapper, intrinsics refinement), brush-strategy training,
//! then mesh extraction (`visloc_gsplat_train::mesh`). Writes
//! `<out>/scene.ply` and `<out>/mesh.ply`; no COLMAP or Python involved.

use std::path::PathBuf;
use std::time::Instant;

use visloc_gsplat_core::ply::save_ply;
use visloc_gsplat_render::GpuContext;
use visloc_gsplat_train::dataset::load_view_rgb_mask;
use visloc_gsplat_train::dual_fisheye::extract_dual_fisheye_frames;
use visloc_gsplat_train::dual_fisheye::LensCalibration;
use visloc_gsplat_train::init::seed_scene;
use visloc_gsplat_train::mesh::{extract_from_splat, MeshOptions};
use visloc_gsplat_train::metrics::psnr_masked;
use visloc_gsplat_train::photos::{
    build_photo_dataset, calibrate_insv_lenses, insv_camera, insv_lens_library_file,
    insv_lenses_from_library, insv_lenses_mismatch, parse_camera_row, BackLens, PhotoSfmConfig,
};
use visloc_gsplat_train::trainer::{TrainConfig, Trainer};

const USAGE: &str = "\
usage: gsplat_photos --images <folder> --out <work dir> [options]
       gsplat_photos --insv <VIDEO.insv> --out <work dir> [options]

A folder of photos -> camera poses (COLMAP model in <out>/sparse/0),
3D Gaussian splats (<out>/scene.ply) and a mesh (<out>/mesh.ply).

training:
  --steps 30000            training steps (0: SfM only)
  --no-mesh                skip the mesh
  --normal-weight 0        normal regularisation weight (e.g. 0.005)
  --appearance             per-photo colour correction
  --mask-black N           leave near-black pixels (channels <= N) out of the loss
  --max-angle DEG          leave pixels past DEG off --camera's axis out of the loss
                           (e.g. 100: a 200° fisheye's image circle)
  --masks DIR              per-image masks (PNG, zero = masked out; photo a.jpg's mask is
                           DIR/a.jpg.png or DIR/a.png, resized to the working images but of
                           their aspect): no SIFT keypoint is kept on a masked-out pixel, and
                           the pixels are left out of the loss. Every photo needs a mask
  --camera-mask FILE       one such mask for every photo (of their aspect), for what moves
                           with the camera (a tripod, a monopod); with --masks, a pixel is
                           masked out where either mask has it out
  --flip-mask              with --masks or --camera-mask: 255 is masked out instead, 0 kept
SfM:
  --max-size 1600          longest image side
  --focal PX               focal length prior (default: EXIF, else 1.2 x the long side)
  --principal-point CX,CY  principal point prior (default: image centre)
  --camera \"MODEL W H P..\" the photos' calibrated camera, a cameras.txt row without its id
                           (any COLMAP model, e.g. OPENCV_FISHEYE or THIN_PRISM_FISHEYE),
                           scaled to the working images and held fixed; SfM and training
                           follow its lens on the images as they are
  --refine-camera          refine --camera's focal length, principal point and distortion
                           instead (a rough model, e.g. a fisheye's with zero distortion)
  --back-images DIR        a dual fisheye's back lens: its photos, paired with --images' by
                           name once each folder's common ending is cut off (IMG_1_fisheye1
                           with IMG_1_fisheye2); both lenses solved as one rig, the back lens
                           starting half a turn about the vertical, a frame held out whole
  --back-camera \"MODEL W H P..\"  the back lens's calibrated camera, held fixed
  --back-camera-mask FILE  the back lens's --camera-mask
  --no-refine-intrinsics   keep the intrinsics fixed
  --refine-intrinsics-max N  skip the final intrinsics refinement above N photos
  --focal-prior-sigma S    a focal length known well (--focal or EXIF): the mapper
                           holds it, the final refinement keeps it within S of it
                           (relative; 1e-5 holds it)
  --exhaustive-max 300     match every pair up to this many photos
  --window 20              past --exhaustive-max: match a sliding window
  --retrieval K            past --exhaustive-max: also the K most similar photos
  --max-keypoints 8192     SIFT keypoints per image
  --stream-images          keep one image in memory at a time (read from the working PNGs
                           written to <out>/images) instead of all: peak RAM no longer scales
                           with the number of photos; same result
  --sift-threads N         threads for SIFT extraction (each holds one image's scale space,
                           ~7 GB at 3840 px). Default: all cores; with --stream-images, as
                           many as fit in half the machine's memory (at least 1)
  --sift-opt key=value     extra SIFT settings (repeatable)
  --match-f32              match f32 descriptors on the GPU (4x the memory of u8)
  --match-u8               match COLMAP's u8 descriptors on the GPU (the default)
  --no-complete-model      leave the largest model as the mapper built it
360-degree panoramas:
  --equirect               cut each panorama into six cube faces (one rig)
  --equirect-independent-faces  solve each face as its own camera
  --equirect-native        SfM on the panoramas as equirectangular cameras
  --insv VIDEO.insv        the photos are this Insta360 video's dual-fisheye frames (lenses
                           side by side): five faces per lens from its lens calibration;
                           its IMU scales the model to metres. Without --images, the frames
                           are cut with ffmpeg into <out>/frames
  --frame-step 10          with --insv and no --images: every N-th video frame
  --insv-calibrate         with --insv: reconstruct once into <out>/calibration, calibrate
                           both lenses' optical centres and focal lengths from it
                           (<out>/lenses.txt), then reconstruct with the calibrated lenses
  --insv-calibrate-passes 4
                           with --insv-calibrate: calibrate again from a run cut with the
                           calibration, up to N runs, until the focal lengths change by
                           less than 0.05 % (a calibration lands nearer the run it starts
                           from; docs/insta360_lens.md)
  --insv-lenses FILE       with --insv: cut the faces from the lenses in this lenses.txt
  --insv-lens-dir DIR      with --insv: a lens library, one lenses.txt per camera and video
                           resolution (<serial>_<side>px.txt). Without --insv-lenses the
                           video's camera's is used; --insv-calibrate adds a missing one
  --insv-lens-masks FRONT BACK
                           with --insv: one mask per lens image (its square half of the
                           frame, any resolution, 0 = masked out; --flip-mask swaps) for
                           what sits still in every frame, such as a helmet: no keypoints
                           there, and left out of training
  --window-cross-lens      with --insv: the window also pairs faces across the two lenses
                           (off: same lens only, half the pairs)
metric scale (video frames named by frame number):
  --imu FILE               IMU log of the camera (an Insta360 video, .insv or .mp4, read
                           from its trailer; or CSV: SI, EuRoC or OverMaps360 counts);
                           scales the model to metres (<out>/imu_scale.txt). Each frame's
                           time comes from the video's trailer, else the frame timing is
                           searched from the gyro
  --imu-frame-times CSV    each frame's time on the IMU's clock instead: a header with a
                           `frame` column and a `t_ms` or `t_s` column
  --imu-max-gap S          rotation pairs at most S seconds apart (default with known
                           times: three times their median spacing)
  --imu-frame-period S     search the frame timing anyway, from S seconds per frame number
devices:
  --cpu                    extract SIFT and match on the CPU
  --cpu-sift               extract SIFT on the CPU
  --gpu-ba                 solve large bundle adjustments on the GPU

See docs/photos_to_splat.md.";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut images: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut sfm = PhotoSfmConfig::default();
    let mut steps = 30_000usize;
    let mut mesh = true;
    let mut normal_weight = 0.0f32;
    let mut appearance = false;
    let mut frame_step = 10u32;
    let mut insv_calibrate = false;
    let mut insv_calibrate_passes = 4usize;
    let mut insv_lens_dir: Option<PathBuf> = None;
    let (mut back_images, mut back_camera, mut back_mask) = (None, None, None);
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--images" => images = Some(PathBuf::from(next()?)),
            "--out" => out = Some(PathBuf::from(next()?)),
            "--steps" => steps = next()?.parse()?,
            "--max-size" => sfm.max_size = next()?.parse()?,
            "--focal" => sfm.focal_px = Some(next()?.parse()?),
            "--camera" => sfm.camera = Some(parse_camera_row(&next()?)?),
            "--refine-camera" => sfm.refine_camera = true,
            // A dual fisheye's back lens, solved with the front one as a rig.
            "--back-images" => back_images = Some(PathBuf::from(next()?)),
            "--back-camera" => back_camera = Some(parse_camera_row(&next()?)?),
            "--back-camera-mask" => back_mask = Some(PathBuf::from(next()?)),
            "--principal-point" => {
                let value = next()?;
                let (x, y) = value
                    .split_once(',')
                    .ok_or("--principal-point takes CX,CY")?;
                sfm.principal_point = Some((x.trim().parse()?, y.trim().parse()?));
            }
            "--no-refine-intrinsics" => sfm.refine_intrinsics = false,
            // Skip the final intrinsics refinement above this many
            // registered photos (default: never).
            "--refine-intrinsics-max" => sfm.refine_intrinsics_max_images = next()?.parse()?,
            "--focal-prior-sigma" => sfm.focal_prior_sigma = Some(next()?.parse()?),
            // Match every pair up to this many photos; beyond it, a sliding
            // window of `--window` photos over the sorted file names.
            "--exhaustive-max" => sfm.exhaustive_max = next()?.parse()?,
            "--window" => sfm.window = next()?.parse()?,
            // Past --exhaustive-max: also match each photo with its N most
            // similar photos by appearance (VLAD), e.g. to join revisits.
            "--retrieval" => sfm.retrieval_k = next()?.parse()?,
            "--match-f32" => sfm.match_u8 = Some(false),
            "--match-u8" => sfm.match_u8 = Some(true),
            // Leave near-black regions (channels <= N, e.g. blacked-out
            // people and cars) out of the training loss and the PSNR.
            "--mask-black" => sfm.mask_black = Some(next()?.parse()?),
            "--max-angle" => sfm.max_angle = Some(next()?.parse()?),
            // One image in memory at a time instead of all of them.
            "--stream-images" => sfm.stream_images = true,
            "--sift-threads" => sfm.sift_threads = Some(next()?.parse()?),
            // Per-image masks: keypoints stay off the masked-out pixels, which
            // are also left out of the training loss.
            "--masks" => sfm.mask_dir = Some(PathBuf::from(next()?)),
            "--camera-mask" => sfm.camera_mask = Some(PathBuf::from(next()?)),
            "--flip-mask" => sfm.mask_flip = true,
            "--max-keypoints" => sfm.sift_max_keypoints = next()?.parse()?,
            // Extra SIFT settings, e.g. `--sift-opt affine=1 --sift-opt
            // domain_size_pooling=1` for strongly oblique / wide-baseline photos.
            "--sift-opt" => sfm.sift_overrides.push(next()?),
            "--cpu" => sfm.gpu = false,
            // Large bundle adjustments' reduced camera systems on the GPU.
            "--gpu-ba" => sfm.gpu_ba = true,
            // SIFT on the CPU (the default extracts on the GPU).
            "--cpu-sift" => sfm.gpu_sift = false,
            // Leave the largest model as the mapper built it.
            "--no-complete-model" => sfm.complete_model = false,
            // The defaults, kept for older command lines.
            "--gpu-sift" => sfm.gpu_sift = true,
            "--complete-model" => sfm.complete_model = true,
            // 360° panoramas -> six cube faces each.
            "--equirect" => sfm.equirect = true,
            // Each face its own camera instead of a six-face rig.
            "--equirect-independent-faces" => sfm.equirect_rig = false,
            // SfM on the panoramas as equirectangular cameras.
            "--equirect-native" => sfm.equirect_native = true,
            // Scale the model to metres from the camera's IMU log.
            "--imu" => sfm.imu = Some(PathBuf::from(next()?)),
            "--insv" => sfm.insv = Some(PathBuf::from(next()?)),
            "--insv-calibrate" => insv_calibrate = true,
            "--insv-calibrate-passes" => insv_calibrate_passes = next()?.parse::<usize>()?.max(1),
            "--insv-lens-dir" => insv_lens_dir = Some(PathBuf::from(next()?)),
            "--insv-lens-masks" => {
                let front = PathBuf::from(next()?);
                sfm.insv_lens_masks = Some([front, PathBuf::from(next()?)]);
            }
            "--insv-lenses" => {
                let path = PathBuf::from(next()?);
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                sfm.insv_lenses = Some(
                    LensCalibration::from_text(&text)
                        .map_err(|e| format!("{}: {e}", path.display()))?,
                );
            }
            "--frame-step" => frame_step = next()?.parse()?,
            "--imu-frame-period" => sfm.imu_frame_period = Some(next()?.parse()?),
            "--imu-frame-times" => sfm.imu_frame_times = Some(PathBuf::from(next()?)),
            "--imu-max-gap" => sfm.imu_max_gap = Some(next()?.parse()?),
            "--window-cross-lens" => sfm.window_cross_lens = true,
            "--no-mesh" => mesh = false,
            "--normal-weight" => normal_weight = next()?.parse()?,
            // Per-photo colour correction (varying exposure / white balance).
            "--appearance" => appearance = true,
            other => return Err(format!("unknown argument {other} (--help lists them)").into()),
        }
    }
    sfm.back_lens = match (back_images, back_camera) {
        (Some(images), Some(camera)) => Some(BackLens {
            images,
            camera,
            camera_mask: back_mask,
        }),
        (None, None) if back_mask.is_none() => None,
        _ => return Err("--back-images and --back-camera go together".into()),
    };
    let out = out.ok_or("--out <work dir> is required (--help for usage)")?;
    std::fs::create_dir_all(&out)?;
    let images = match (images, &sfm.insv) {
        (Some(images), _) => images,
        // The video's frames, cut once into <out>/frames.
        (None, Some(video)) => {
            let frames = out.join("frames");
            let have = std::fs::read_dir(&frames).map_or(0, |d| {
                d.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().is_some_and(|x| x == "jpg"))
                    .count()
            });
            if have > 0 {
                println!("insv: reusing the {have} frames in {}", frames.display());
            } else {
                let lenses = visloc_io::insv::read_insv_telemetry(video)?.lenses;
                let t = Instant::now();
                let n =
                    extract_dual_fisheye_frames(video, &frames, frame_step, &lenses, sfm.max_size)?;
                println!(
                    "insv: cut {n} frames (every {frame_step}th) into {} with ffmpeg ({:.1} s)",
                    frames.display(),
                    t.elapsed().as_secs_f64()
                );
            }
            frames
        }
        (None, None) => return Err("--images <folder> is required (--help for usage)".into()),
    };
    if let Some(video) = &sfm.insv {
        if let Some(cal) = &sfm.insv_lenses {
            for wrong in insv_lenses_mismatch(cal, video) {
                println!("insv: WARNING: --insv-lenses {wrong}");
            }
        } else if let Some(dir) = &insv_lens_dir {
            match insv_lenses_from_library(dir, video)? {
                (file, Some(cal)) => {
                    println!(
                        "insv: lenses from {} (focal lengths x{:.4} / x{:.4})",
                        file.display(),
                        cal.focal_scales[0],
                        cal.focal_scales[1]
                    );
                    sfm.insv_lenses = Some(cal);
                }
                (file, None) if !insv_calibrate => println!(
                    "insv: WARNING: no {} for this camera and resolution: the faces are cut \
                     from the factory lens model, which can be off by a few per cent in scale \
                     (an X5 at 5.7K: 2 %; docs/insta360_lens.md). --insv-calibrate \
                     --insv-lens-dir {} makes it",
                    file.display(),
                    dir.display()
                ),
                (_, None) => {}
            }
        } else if !insv_calibrate {
            println!(
                "insv: the factory lens model (no --insv-lenses or --insv-lens-dir; \
                 docs/insta360_lens.md)"
            );
        }
    }
    let t0 = Instant::now();
    if insv_calibrate {
        if sfm.insv.is_none() {
            return Err("--insv-calibrate needs --insv".into());
        }
        // Each pass calibrates from a run cut with the previous pass's
        // lenses (the factory model, or --insv-lenses, first): a calibration
        // lands nearer the focal lengths of the run it starts from, so it
        // is repeated until it stands still (docs/insta360_lens.md).
        let mut cal = None;
        for pass in 1..=insv_calibrate_passes {
            let first = if pass == 1 {
                out.join("calibration")
            } else {
                out.join(format!("calibration-{pass}"))
            };
            std::fs::create_dir_all(&first)?;
            println!(
                "insv: calibration pass {pass}/{insv_calibrate_passes}: reconstructing into {}",
                first.display()
            );
            build_photo_dataset(&images, &first, &sfm, &mut |m: &str| println!("{m}"))?;
            let next = calibrate_insv_lenses(&first, &sfm, &mut |m: &str| println!("{m}"))?;
            let start = sfm
                .insv_lenses
                .as_ref()
                .map_or([1.0; 2], |c| c.focal_scales);
            let change = (0..2)
                .map(|k| (next.focal_scales[k] / start[k] - 1.0).abs())
                .fold(0.0, f64::max);
            println!(
                "insv: calibration pass {pass}: focal lengths x{:.4} / x{:.4}, {:.3} % from \
                 the lenses the pass's run was cut with",
                next.focal_scales[0],
                next.focal_scales[1],
                100.0 * change
            );
            sfm.insv_lenses = Some(next.clone());
            cal = Some(next);
            if change < 5e-4 {
                break;
            }
            if pass == insv_calibrate_passes {
                println!(
                    "insv: WARNING: the calibration still moved {:.3} % in its last pass \
                     (--insv-calibrate-passes {insv_calibrate_passes})",
                    100.0 * change
                );
            }
        }
        let cal = cal.expect("at least one pass");
        std::fs::write(out.join("lenses.txt"), cal.to_text())?;
        if let (Some(dir), Some(video)) = (&insv_lens_dir, &sfm.insv) {
            let (serial, side) = insv_camera(video)?;
            let file = insv_lens_library_file(dir, &serial, side);
            if file.exists() {
                println!(
                    "insv: {} kept; the new calibration is in {} (copy it over to use it \
                     from now on)",
                    file.display(),
                    out.join("lenses.txt").display()
                );
            } else {
                std::fs::create_dir_all(dir)?;
                std::fs::write(&file, cal.to_text())?;
                println!(
                    "insv: calibration saved to the lens library: {}",
                    file.display()
                );
            }
        }
        sfm.insv_lenses = Some(cal);
        println!(
            "insv: reconstructing with the calibrated lenses ({:.1} s so far)",
            t0.elapsed().as_secs_f64()
        );
    }

    let (dataset, points, report) =
        build_photo_dataset(&images, &out, &sfm, &mut |m: &str| println!("{m}"))?;
    println!(
        "sfm done in {:.1}s: {}/{} registered, focal {:.1} -> {:.1} px ({}), {} points",
        t0.elapsed().as_secs_f64(),
        report.registered,
        report.images,
        report.focal_prior,
        report.focal,
        report.focal_source,
        report.points
    );
    if let Some(scale) = report.metric_scale {
        println!("model in metres: {scale:.4} m per SfM unit (<out>/imu_scale.txt)");
    }
    if steps == 0 {
        return Ok(());
    }

    let init = seed_scene(&points, 3);
    let cfg = TrainConfig {
        steps,
        normal_weight,
        appearance,
        alpha_mask: sfm.mask_black.is_some()
            || sfm.max_angle.is_some()
            || sfm.mask_dir.is_some()
            || sfm.camera_mask.is_some(),
        ..TrainConfig::brush_preset()
    };
    let t_train = Instant::now();
    let mut trainer = Trainer::new(GpuContext::new()?, &dataset, &init, cfg)?;
    for step in 1..=steps {
        trainer.step()?;
        if step % 1000 == 0 {
            println!(
                "step {step:6}  l1 {:.4}  gaussians {}  ({:.0}s)",
                trainer.take_mean_loss(),
                trainer.num_gaussians(),
                t_train.elapsed().as_secs_f64()
            );
        }
    }
    let mut sum = 0.0;
    for v in &dataset.eval {
        let (gt, valid) = load_view_rgb_mask(v)?;
        sum += psnr_masked(&trainer.render(&v.camera).rgb, &gt, valid.as_deref());
    }
    println!(
        "trained {steps} steps in {:.1}s; held-out psnr {:.2} over {} views",
        t_train.elapsed().as_secs_f64(),
        sum / dataset.eval.len().max(1) as f64,
        dataset.eval.len()
    );
    let scene = trainer.scene();
    drop(trainer);
    let ply = out.join("scene.ply");
    save_ply(&scene, &ply)?;
    println!("wrote {}", ply.display());

    if mesh {
        let views: Vec<_> = dataset
            .train
            .iter()
            .chain(&dataset.eval)
            .map(|v| &v.camera)
            .collect();
        let support: Vec<[f32; 3]> = points
            .iter()
            .map(|p| [p.position.x, p.position.y, p.position.z])
            .collect();
        let (m, summary, _) = extract_from_splat(
            GpuContext::new()?,
            &scene,
            &views,
            &support,
            &MeshOptions::default(),
        )?;
        println!("{summary}");
        let path = out.join("mesh.ply");
        m.write_ply(&path)?;
        println!("wrote {}", path.display());
    }
    println!("total {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
