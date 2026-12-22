//! Places one dual-fisheye round in an earlier round of the same building,
//! from what the two reconstructions (`gsplat_photos --insv`, in metres)
//! have in common: no markers, no start position.
//!
//! ```text
//! insv_rounds map RUN OUT.map [--frames DIR --video V.mp4 --lens-dir LENSES]
//! insv_rounds match BASE.map QUERY.map OUT.json [--seconds-per-frame 0.5]
//!     [--retrieve 10] [--query-step 1] [--query-from F] [--query-to F]
//!     [--base-from F] [--base-to F] [--base-without F..G]
//! ```
//!
//! (`cargo run --release -p visloc-gsplat-train --features gpu,euroc
//! --example insv_rounds -- ...`)
//!
//! `map` keeps a run's landmarks with one descriptor each, and which frame
//! sees which: about a tenth of the features, and all `match` needs, so the
//! images can go. It reads the lens faces in `RUN/images`; when they are
//! gone, `--frames` (with `lens0/` and `lens1/`) cuts them again with the
//! lens library's calibration.
//!
//! `match` localizes every query frame against the base landmarks on its
//! own, all ten lens faces as one rig, and lets the frames vote on the one
//! rigid transform between the rounds. The result is `accepted` only with a
//! stretch of the round where nearly every frame agrees. A storey that is
//! missing from the base can look like the one below it: such frames are
//! recognized here and there, with few landmarks, and even agree with each
//! other, so neither their number nor their agreement is enough.
//!
//! The frame options name frames by their number (`000015.jpg` is 15) and
//! are for testing: parts of a round, or a base without the right place.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt::Write as _;
use std::io::{Read, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{Matrix3, Point2, Point3, Quaternion, UnitQuaternion, Vector3};
use rayon::prelude::*;
use visloc_core::geometry::{Pose, SE3};
use visloc_core::types::Camera;
use visloc_gsplat_train::dual_fisheye::{lens_face, lens_face_rotations, FisheyeLens};
use visloc_gsplat_train::euroc::apply_sift_override;
use visloc_gsplat_train::photos::insv_lenses_from_library;
use visloc_sift_gpu::{FeatureBank, GpuContext, GpuMatcher, VlfeatSiftGpu};
use visloc_vision::features::sift::{GrayImage, SiftConfig, SiftNormalization};
use visloc_vision::place_recognition::{vlad, Vocabulary};
use visloc_vision::pnp::{
    GeneralizedCameraRig, GeneralizedCorrespondence2D3D, GeneralizedPnPRansac, RigSensor,
};

type Res<T> = Result<T, Box<dyn Error>>;

const FACES: usize = 10;
const DIM: usize = 128;
/// Inliers a frame needs to count as localized (visloc's localizer uses 30).
const MIN_INLIERS: usize = 30;
/// Frames agree on a placement within this distance and angle.
const AGREE_M: f64 = 0.25;
const AGREE_DEG: f64 = 3.0;
/// A placement is accepted when this share of the frames in some stretch of
/// this many seconds agree with it (localized or not, all count).
const STRETCH_S: f64 = 10.0;
const STRETCH_SHARE: f64 = 0.8;
/// ... and at most this share of the localized frames disagree.
const MAX_STRAY: f64 = 0.3;
/// Correspondences RANSAC scores; the pose is then scored on all of them.
const RANSAC_CAP: usize = 1500;
const REPROJ_PX: f64 = 4.0;

/// A round's model: poses of whole frames, and where the faces sit on them.
struct Round {
    camera: Camera,
    points: HashMap<u64, Point3<f64>>,
    frames: Vec<Frame>,
    sensor_from_rig: Vec<SE3>,
}

struct Frame {
    /// Its place in the run's list of frames.
    index: usize,
    /// The frame's file name in `lens0/` and `lens1/`.
    file: String,
    /// Rig (front lens's front face) from the world.
    rig_from_world: SE3,
    /// Per face, the observations (x, y, point id).
    observations: Vec<Vec<(f64, f64, u64)>>,
}

fn read_round(run: &Path) -> Res<Round> {
    let read = |name: &str| {
        let path = run.join(name);
        std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let lines = |t: &str| -> Vec<String> {
        t.lines()
            .filter(|l| !l.starts_with('#'))
            .map(str::to_owned)
            .collect()
    };
    let cameras = lines(&read("sparse/0/cameras.txt")?);
    let c: Vec<&str> = cameras
        .first()
        .ok_or("no camera")?
        .split_whitespace()
        .collect();
    if cameras.iter().filter(|l| !l.trim().is_empty()).count() != 1 || c.get(1) != Some(&"PINHOLE")
    {
        return Err("expected one PINHOLE camera (the lens faces)".into());
    }
    let p: Vec<f64> = c[4..].iter().map(|v| v.parse()).collect::<Result<_, _>>()?;
    let camera = Camera::pinhole(1, c[2].parse()?, c[3].parse()?, p[0], p[1], p[2], p[3]);
    let mut points = HashMap::new();
    for l in lines(&read("sparse/0/points3D.txt")?) {
        let mut f = l.split_whitespace();
        let Some(id) = f.next() else { continue };
        let v: Vec<f64> = f.take(3).map(|v| v.parse()).collect::<Result<_, _>>()?;
        points.insert(id.parse()?, Point3::new(v[0], v[1], v[2]));
    }
    // frame_00012.png PATH/000015.jpg front lens front
    let files: Vec<String> = read("image_names.txt")?
        .lines()
        .step_by(FACES)
        .map(|l| {
            let label = l.split_once(' ').map_or("", |(_, r)| r);
            let path = label
                .rsplit_once(" front lens")
                .map_or(label, |(path, _)| path);
            Path::new(path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .ok_or_else(|| format!("image_names.txt: {l:?}"))
        })
        .collect::<Result<_, _>>()?;
    type Face = (SE3, Vec<(f64, f64, u64)>);
    let mut faces: HashMap<usize, Face> = HashMap::new();
    // Two lines an image; the second is empty for an image without points.
    let images = lines(&read("sparse/0/images.txt")?);
    for two in images.chunks(2) {
        let f: Vec<&str> = two[0].split_whitespace().collect();
        if f.len() < 10 {
            continue;
        }
        let v: Vec<f64> = f[1..8]
            .iter()
            .map(|v| v.parse())
            .collect::<Result<_, _>>()?;
        let pose = SE3 {
            rotation: UnitQuaternion::from_quaternion(Quaternion::new(v[0], v[1], v[2], v[3])),
            translation: Vector3::new(v[4], v[5], v[6]),
        };
        let index: usize = f[9]
            .trim_start_matches("frame_")
            .trim_end_matches(".png")
            .parse()?;
        let o: Vec<&str> = two
            .get(1)
            .map_or(Vec::new(), |l| l.split_whitespace().collect());
        let mut obs = Vec::with_capacity(o.len() / 3);
        for t in o.chunks_exact(3) {
            if let Ok(id) = t[2].parse::<u64>() {
                obs.push((t[0].parse()?, t[1].parse()?, id));
            }
        }
        faces.insert(index, (pose, obs));
    }
    // The faces' places on the rig, from the first frame with all of them.
    let whole = (0..files.len())
        .find(|f| (0..FACES).all(|k| faces.contains_key(&(f * FACES + k))))
        .ok_or("no frame has all ten faces")?;
    let world_from_rig = faces[&(whole * FACES)].0.inverse();
    let sensor_from_rig: Vec<SE3> = (0..FACES)
        .map(|k| faces[&(whole * FACES + k)].0.compose(&world_from_rig))
        .collect();
    let mut frames = Vec::new();
    let mut spread = 0f64;
    for (f, file) in files.into_iter().enumerate() {
        let Some(k) = (0..FACES).find(|k| faces.contains_key(&(f * FACES + k))) else {
            continue;
        };
        let rig_from_world = sensor_from_rig[k]
            .inverse()
            .compose(&faces[&(f * FACES + k)].0);
        for (j, s) in sensor_from_rig.iter().enumerate() {
            if let Some((pose, _)) = faces.get(&(f * FACES + j)) {
                let d =
                    s.compose(&rig_from_world).inverse().translation - pose.inverse().translation;
                spread = spread.max(d.norm());
            }
        }
        let observations = (0..FACES)
            .map(|j| {
                faces
                    .remove(&(f * FACES + j))
                    .map_or(Vec::new(), |(_, o)| o)
            })
            .collect();
        frames.push(Frame {
            index: f,
            file,
            rig_from_world,
            observations,
        });
    }
    println!(
        "{}: {} frames, {} points, faces off the common rig by at most {:.4} m",
        run.display(),
        frames.len(),
        points.len(),
        spread
    );
    Ok(Round {
        camera,
        points,
        frames,
        sensor_from_rig,
    })
}

/// A frame's keypoints and descriptors, face by face.
type Features = Vec<(Vec<Point2<f64>>, Vec<Vec<f32>>)>;

struct Extractor {
    sift: VlfeatSiftGpu,
    config: SiftConfig,
}

impl Extractor {
    fn new() -> Res<Self> {
        // As `photos::build_photo_dataset` sets it, so that the keypoints
        // are the model's.
        let mut config = SiftConfig {
            max_keypoints: 8192,
            normalization: SiftNormalization::L1Root,
            ..SiftConfig::default()
        };
        for o in [
            "descriptor_magnification=3",
            "max_orientations=2",
            "prefer_larger_scale=1",
            "vlfeat_compatible_detector=1",
            "vlfeat_compatible_descriptor=1",
            "vlfeat_bilinear_orientations=1",
        ] {
            apply_sift_override(&mut config, o)?;
        }
        Ok(Self {
            sift: VlfeatSiftGpu::new(GpuContext::new()?),
            config,
        })
    }

    fn extract(&mut self, faces: &[Vec<f32>], size: u32) -> Res<Features> {
        let images = faces
            .iter()
            .map(|g| GrayImage::new(size as usize, size as usize, g))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(self
            .sift
            .extract_batch(&images, &self.config)?
            .into_iter()
            .map(|(kps, desc)| {
                (
                    kps.iter().map(|k| Point2::new(k.x, k.y)).collect(),
                    desc.into_iter()
                        .map(|d| d.into_iter().map(|v| v.trunc() / 512.0).collect())
                        .collect(),
                )
            })
            .collect())
    }
}

/// The ten grey faces of one frame.
fn cut_faces(dir: &Path, file: &str, lenses: &[FisheyeLens; 2], size: u32) -> Res<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(FACES);
    for (l, lens) in lenses.iter().enumerate() {
        let path = dir.join(format!("lens{l}")).join(file);
        let img = image::open(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .to_rgb8();
        out.par_extend(
            lens_face_rotations()
                .par_iter()
                .map(|(_, r)| grey(&lens_face(&img, lens, r, size))),
        );
    }
    Ok(out)
}

fn lenses_of(video: &Path, lens_dir: &Path, side: u32) -> Res<[FisheyeLens; 2]> {
    let lenses = visloc_io::insv::read_insta360_lenses(video)?;
    let [front, back] = lenses.as_slice() else {
        return Err(format!("{}: not two lenses", video.display()).into());
    };
    let factory = [
        FisheyeLens::from_insv(front, side),
        FisheyeLens::from_insv(back, side),
    ];
    let (file, cal) = insv_lenses_from_library(lens_dir, video)?;
    let cal = cal.ok_or_else(|| format!("no lens calibration {}", file.display()))?;
    Ok(cal.apply(&factory, side))
}

/// Where the ten lens faces of a frame come from.
enum Cut {
    /// `frame_00000.png`, as the run cut them.
    Faces(PathBuf),
    /// Cut again from the lens images.
    Lenses {
        dir: PathBuf,
        video: PathBuf,
        lens_dir: PathBuf,
    },
}

/// Runs `each` on every frame's features, in order.
fn for_features(
    round: &Round,
    cut: &Cut,
    extractor: &mut Extractor,
    each: &mut dyn FnMut(usize, Features) -> Res<()>,
) -> Res<()> {
    let size = round.camera.width;
    let lenses = match cut {
        Cut::Faces(_) => None,
        Cut::Lenses {
            dir,
            video,
            lens_dir,
        } => {
            let first = dir.join("lens0").join(&round.frames[0].file);
            let side = image::image_dimensions(&first)
                .map_err(|e| format!("{}: {e}", first.display()))?
                .1;
            Some((dir, lenses_of(video, lens_dir, side)?))
        }
    };
    let faces_of = |f: usize| -> Res<Vec<Vec<f32>>> {
        let frame = &round.frames[f];
        match (cut, &lenses) {
            (Cut::Lenses { .. }, Some((dir, lenses))) => cut_faces(dir, &frame.file, lenses, size),
            (Cut::Faces(dir), _) => (0..FACES)
                .map(|k| {
                    let path = dir.join(format!("frame_{:05}.png", frame.index * FACES + k));
                    let img = image::open(&path)
                        .map_err(|e| format!("{}: {e}", path.display()))?
                        .to_rgb8();
                    if img.dimensions() != (size, size) {
                        return Err(format!("{}: not {size} px", path.display()).into());
                    }
                    Ok(grey(&img))
                })
                .collect(),
            _ => Err("no lenses".into()),
        }
    };
    let t = Instant::now();
    let all: Vec<usize> = (0..round.frames.len()).collect();
    for (n, chunk) in all.chunks(8).enumerate() {
        let faces: Vec<Vec<Vec<f32>>> = chunk
            .par_iter()
            .map(|&f| faces_of(f).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        for (&f, faces) in chunk.iter().zip(&faces) {
            each(f, extractor.extract(faces, size)?)?;
        }
        if n % 10 == 9 {
            println!(
                "  {} of {} frames, {:.0} s",
                (n + 1) * 8,
                all.len(),
                t.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

fn grey(img: &image::RgbImage) -> Vec<f32> {
    img.pixels()
        .map(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0)
        .collect()
}

/// A round as `match` needs it.
struct Map {
    camera: Camera,
    sensor_from_rig: Vec<SE3>,
    points: Vec<Point3<f64>>,
    /// One descriptor (SIFT's bytes) a point.
    descriptors: Vec<u8>,
    frames: Vec<MapFrame>,
}

struct MapFrame {
    file: String,
    rig_from_world: SE3,
    /// Per face: the pixels of its landmarks, and which.
    seen: Vec<Vec<(Point2<f64>, u32)>>,
}

const MAGIC: &[u8; 8] = b"VLROUND1";

impl Map {
    fn descriptor(&self, point: u32) -> Vec<f32> {
        let at = point as usize * DIM;
        self.descriptors[at..at + DIM]
            .iter()
            .map(|&b| b as f32 / 512.0)
            .collect()
    }

    /// The landmarks a frame sees, each once.
    fn landmarks(&self, frame: &MapFrame) -> Vec<u32> {
        let mut ids: Vec<u32> = frame.seen.iter().flatten().map(|s| s.1).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn write(&self, path: &Path) -> Res<()> {
        let mut b: Vec<u8> = MAGIC.to_vec();
        let u = |b: &mut Vec<u8>, v: usize| -> Res<()> {
            b.extend(u32::try_from(v)?.to_le_bytes());
            Ok(())
        };
        let pose = |b: &mut Vec<u8>, t: &SE3| {
            let (q, t) = (t.rotation.quaternion(), t.translation);
            for v in [q.w, q.i, q.j, q.k, t.x, t.y, t.z] {
                b.extend(v.to_le_bytes());
            }
        };
        u(&mut b, self.camera.width as usize)?;
        u(&mut b, self.camera.height as usize)?;
        for v in &self.camera.params {
            b.extend(v.to_le_bytes());
        }
        u(&mut b, self.sensor_from_rig.len())?;
        self.sensor_from_rig.iter().for_each(|s| pose(&mut b, s));
        u(&mut b, self.points.len())?;
        for p in &self.points {
            for v in p.iter() {
                b.extend((*v as f32).to_le_bytes());
            }
        }
        b.extend(&self.descriptors);
        u(&mut b, self.frames.len())?;
        for f in &self.frames {
            u(&mut b, f.file.len())?;
            b.extend(f.file.as_bytes());
            pose(&mut b, &f.rig_from_world);
            for face in &f.seen {
                u(&mut b, face.len())?;
                for (p, id) in face {
                    b.extend((p.x as f32).to_le_bytes());
                    b.extend((p.y as f32).to_le_bytes());
                    b.extend(id.to_le_bytes());
                }
            }
        }
        // Never a half map under the final name.
        let part = path.with_extension("part");
        std::fs::File::create(&part)
            .and_then(|mut f| f.write_all(&b).and_then(|()| f.sync_all()))
            .and_then(|()| std::fs::rename(&part, path))
            .map_err(|e| format!("{}: {e}", path.display()).into())
    }

    fn read(path: &Path) -> Res<Self> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return Err("not a round map of this version".into());
        }
        let (w, h) = (r.u32()?, r.u32()?);
        let p = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
        let camera = Camera::pinhole(1, w, h, p[0], p[1], p[2], p[3]);
        if r.u32()? as usize != FACES {
            return Err("not ten lens faces".into());
        }
        let sensor_from_rig = (0..FACES).map(|_| r.pose()).collect::<Result<_, _>>()?;
        let n = r.u32()? as usize;
        let points = r
            .take(n.checked_mul(12).ok_or("too many points")?)?
            .chunks_exact(12)
            .map(|c| {
                let v = |k: usize| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]]) as f64;
                Point3::new(v(0), v(4), v(8))
            })
            .collect();
        let descriptors = r
            .take(n.checked_mul(DIM).ok_or("too many points")?)?
            .to_vec();
        let mut frames = Vec::new();
        for _ in 0..r.u32()? {
            let len = r.u32()? as usize;
            let file = String::from_utf8(r.take(len)?.to_vec()).map_err(|e| e.to_string())?;
            let rig_from_world = r.pose()?;
            let mut seen = Vec::with_capacity(FACES);
            for _ in 0..FACES {
                let mut face = Vec::new();
                for _ in 0..r.u32()? {
                    let at = Point2::new(r.f32()? as f64, r.f32()? as f64);
                    let id = r.u32()?;
                    if id as usize >= n {
                        return Err(format!("{file} sees point {id} of {n}"));
                    }
                    face.push((at, id));
                }
                seen.push(face);
            }
            frames.push(MapFrame {
                file,
                rig_from_world,
                seen,
            });
        }
        if !r.0.is_empty() {
            return Err("more bytes than the map needs".into());
        }
        Ok(Self {
            camera,
            sensor_from_rig,
            points,
            descriptors,
            frames,
        })
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.0.len() {
            return Err("the file is cut short".into());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes(b.try_into().map_err(|_| "eight bytes")?))
    }
    fn pose(&mut self) -> Result<SE3, String> {
        let q = Quaternion::new(self.f64()?, self.f64()?, self.f64()?, self.f64()?);
        Ok(SE3 {
            rotation: UnitQuaternion::from_quaternion(q),
            translation: Vector3::new(self.f64()?, self.f64()?, self.f64()?),
        })
    }
}

/// The keypoint at each observation's pixel: `(face, keypoint, point id)`,
/// and how many observations there were.
fn found_again(frame: &Frame, features: &Features) -> (Vec<(usize, usize, u64)>, usize) {
    let (mut out, mut total) = (Vec::new(), 0);
    for (k, (obs, (kps, _))) in frame.observations.iter().zip(features).enumerate() {
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (i, p) in kps.iter().enumerate() {
            grid.entry((p.x.floor() as i64, p.y.floor() as i64))
                .or_default()
                .push(i);
        }
        for &(x, y, id) in obs {
            total += 1;
            let (cx, cy) = (x.floor() as i64, y.floor() as i64);
            let near = (-1..=1)
                .flat_map(|dx| (-1..=1).map(move |dy| (cx + dx, cy + dy)))
                .filter_map(|c| grid.get(&c))
                .flatten()
                .map(|&i| ((kps[i].x - x).hypot(kps[i].y - y), i))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((d, i)) = near {
                if d <= 0.5 {
                    out.push((k, i, id));
                }
            }
        }
    }
    (out, total)
}

/// Descriptors of one landmark kept while a map is made: enough to pick the
/// one most like the others.
const KEEP: usize = 8;

fn most_typical(seen: &[[u8; DIM]]) -> usize {
    let far = |a: &[u8; DIM], b: &[u8; DIM]| -> u32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x.abs_diff(*y) as u32).pow(2))
            .sum()
    };
    (0..seen.len())
        .min_by_key(|&i| seen.iter().map(|d| far(&seen[i], d) as u64).sum::<u64>())
        .unwrap_or(0)
}

fn make_map(run: &Path, out: &Path, args: &HashMap<String, String>) -> Res<()> {
    let t = Instant::now();
    let round = read_round(run)?;
    let mut extractor = Extractor::new()?;
    let mut numbers: HashMap<u64, u32> = HashMap::new();
    let mut points = Vec::new();
    let mut samples: Vec<Vec<[u8; DIM]>> = Vec::new();
    let mut times: Vec<usize> = Vec::new();
    let mut frames: Vec<MapFrame> = Vec::new();
    let (mut found, mut total) = (0usize, 0usize);
    let mut each = |f: usize, features: Features| -> Res<()> {
        let (again, n) = found_again(&round.frames[f], &features);
        found += again.len();
        total += n;
        let mut seen: Vec<Vec<(Point2<f64>, u32)>> = vec![Vec::new(); FACES];
        for (k, i, id) in again {
            let Some(p) = round.points.get(&id) else {
                continue;
            };
            let number = *numbers.entry(id).or_insert_with(|| {
                points.push(*p);
                samples.push(Vec::new());
                times.push(0);
                points.len() as u32 - 1
            });
            seen[k].push((features[k].0[i], number));
            // The first few, then every one at a doubling distance: spread
            // over a long track without keeping it all.
            let at = number as usize;
            times[at] += 1;
            if samples[at].len() < KEEP && (times[at] <= KEEP / 2 || times[at].is_power_of_two()) {
                let d = &features[k].1[i];
                samples[at].push(std::array::from_fn(|j| (d[j] * 512.0) as u8));
            }
        }
        frames.push(MapFrame {
            file: round.frames[f].file.clone(),
            rig_from_world: round.frames[f].rig_from_world.clone(),
            seen,
        });
        Ok(())
    };
    match args.get("frames") {
        Some(dir) => {
            let get = |k: &str| {
                args.get(k)
                    .map(PathBuf::from)
                    .ok_or_else(|| format!("--frames needs --{k}"))
            };
            let cut = Cut::Lenses {
                dir: PathBuf::from(dir),
                video: get("video")?,
                lens_dir: get("lens-dir")?,
            };
            for_features(&round, &cut, &mut extractor, &mut each)?;
        }
        None => for_features(
            &round,
            &Cut::Faces(run.join("images")),
            &mut extractor,
            &mut each,
        )?,
    }
    let share = found as f64 / total.max(1) as f64;
    if share < 0.8 {
        return Err(format!(
            "only {:.0} % of the model's observations are in the images: not the images \
             (or the lens calibration) the run was made with",
            100.0 * share
        )
        .into());
    }
    let descriptors = samples
        .par_iter()
        .flat_map_iter(|s| s[most_typical(s)])
        .collect();
    let map = Map {
        camera: round.camera,
        sensor_from_rig: round.sensor_from_rig,
        points,
        descriptors,
        frames,
    };
    map.write(out)?;
    println!(
        "{}: {} frames, {} landmarks, {:.1} % of the observations, {} MB, {:.0} s",
        out.display(),
        map.frames.len(),
        map.points.len(),
        100.0 * share,
        std::fs::metadata(out)?.len() / 1_000_000,
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

struct Hit {
    inliers: usize,
    /// Rig from the base world.
    pose: SE3,
}

/// The frame's pose from its landmark matches: which landmark, and the pair.
fn solve(rig: &GeneralizedCameraRig, all: &[(u32, GeneralizedCorrespondence2D3D)]) -> Option<Hit> {
    let step = all.len().div_ceil(RANSAC_CAP).max(1);
    let some: Vec<_> = all.iter().step_by(step).map(|c| c.1.clone()).collect();
    let ransac = GeneralizedPnPRansac {
        iterations: 2000,
        reprojection_threshold: REPROJ_PX,
        confidence: Some(0.9999),
        ..GeneralizedPnPRansac::default()
    };
    let mut pose = ransac.estimate(rig, &some)?.pose;
    let errors = |pose: &Pose| -> Vec<(usize, f64)> {
        all.iter()
            .enumerate()
            .filter_map(|(i, (_, c))| {
                let sensor = rig.sensor(c.sensor_index)?;
                let p = sensor
                    .sensor_from_rig
                    .transform_point(&pose.transform_world_point(&c.point3d));
                let e = (sensor.camera.project(&p)? - c.point2d).norm();
                (e <= REPROJ_PX).then_some((i, e))
            })
            .collect()
    };
    // Refit to every inlier of the whole set.
    if let Some(refiner) = &ransac.pose_refiner {
        for _ in 0..2 {
            let inliers: Vec<_> = errors(&pose)
                .iter()
                .map(|&(i, _)| all[i].1.clone())
                .collect();
            if inliers.len() < 6 {
                break;
            }
            pose = refiner.refine_pose(rig, &pose, &inliers)?;
        }
    }
    let ok = errors(&pose);
    // A landmark counts once, whichever faces see it.
    let points: HashSet<u32> = ok.iter().map(|&(i, _)| all[i].0).collect();
    Some(Hit {
        inliers: points.len(),
        pose: pose.world_to_camera,
    })
}

/// One frame's say: the query world's transform to the base world.
#[derive(Clone)]
struct Vote {
    transform: SE3,
    in_query: Vector3<f64>,
    in_base: Vector3<f64>,
}

struct Placement {
    transform: SE3,
    /// Votes that agree with it, by their place in the list.
    agreeing: Vec<usize>,
    rms_m: f64,
}

/// The rigid transform most votes agree with, refitted to those: the mean
/// rotation, then the mean shift of the camera centres.
fn agree(votes: &[Vote]) -> Option<Placement> {
    let close = |t: &SE3| -> Vec<usize> {
        (0..votes.len())
            .filter(|&i| {
                let v = &votes[i];
                (t.transform_vector(&v.in_query) + t.translation - v.in_base).norm() <= AGREE_M
                    && t.rotation.angle_to(&v.transform.rotation).to_degrees() <= AGREE_DEG
            })
            .collect()
    };
    let mut set = votes
        .iter()
        .map(|v| close(&v.transform))
        .max_by_key(Vec::len)?;
    let mut transform = votes[*set.first()?].transform.clone();
    for _ in 0..10 {
        let mut sum = Matrix3::zeros();
        for &i in &set {
            sum += votes[i]
                .transform
                .rotation
                .to_rotation_matrix()
                .into_inner();
        }
        let svd = sum.svd(true, true);
        let (u, vt) = (svd.u?, svd.v_t?);
        let sign = (u * vt).determinant().signum();
        let r = u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sign)) * vt;
        let rotation =
            UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(r));
        let shift = set
            .iter()
            .map(|&i| votes[i].in_base - rotation * votes[i].in_query)
            .sum::<Vector3<f64>>()
            / set.len() as f64;
        transform = SE3 {
            rotation,
            translation: shift,
        };
        let next = close(&transform);
        if next == set || next.is_empty() {
            break;
        }
        set = next;
    }
    let rms = (set
        .iter()
        .map(|&i| {
            let v = &votes[i];
            (transform.transform_vector(&v.in_query) + transform.translation - v.in_base)
                .norm_squared()
        })
        .sum::<f64>()
        / set.len() as f64)
        .sqrt();
    Some(Placement {
        transform,
        agreeing: set,
        rms_m: rms,
    })
}

/// How much longer the base's lengths are than the query's, from the camera
/// centres (Umeyama's scale); `None` when they are too close together.
fn fit_scale(pairs: &[(Vector3<f64>, Vector3<f64>)]) -> Option<f64> {
    let n = pairs.len() as f64;
    if pairs.len() < 3 {
        return None;
    }
    let ma = pairs.iter().map(|p| p.0).sum::<Vector3<f64>>() / n;
    let mb = pairs.iter().map(|p| p.1).sum::<Vector3<f64>>() / n;
    let mut h = Matrix3::zeros();
    let mut var = 0.0;
    for (a, b) in pairs {
        h += (b - mb) * (a - ma).transpose();
        var += (a - ma).norm_squared();
    }
    // A metre of walking says nothing about scale.
    if (var / n).sqrt() < 1.0 {
        return None;
    }
    let svd = h.svd(true, true);
    let sign = (svd.u? * svd.v_t?).determinant().signum();
    Some(svd.singular_values.dot(&Vector3::new(1.0, 1.0, sign)) / var)
}

fn apply(t: &SE3, p: &Vector3<f64>) -> Vector3<f64> {
    t.rotation * p + t.translation
}

/// The largest share of agreeing frames in any `len` frames in a row, and
/// where it starts; a shorter round counts as `len` frames.
fn best_stretch(agrees: &[bool], len: usize) -> (f64, usize) {
    let count = |start: usize| {
        agrees[start..(start + len).min(agrees.len())]
            .iter()
            .filter(|a| **a)
            .count()
    };
    (0..=agrees.len().saturating_sub(len))
        .map(|s| (count(s) as f64 / len as f64, s))
        .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a })
}

/// `000015.jpg` is frame 15.
fn number_of(file: &str) -> Option<u64> {
    Path::new(file).file_stem()?.to_str()?.parse().ok()
}

fn match_rounds(base: &Path, query: &Path, out: &Path, args: &HashMap<String, String>) -> Res<()> {
    let t = Instant::now();
    let number = |k: &str| args.get(k).map(|v| v.parse::<f64>()).transpose();
    let seconds = number("seconds-per-frame")?.unwrap_or(0.5);
    let retrieve = number("retrieve")?.unwrap_or(10.0).max(1.0) as usize;
    let step = number("query-step")?.unwrap_or(1.0).max(1.0) as usize;
    if seconds <= 0.0 || !seconds.is_finite() {
        return Err("--seconds-per-frame must be above 0".into());
    }
    let without = args
        .get("base-without")
        .map(|v| -> Res<(f64, f64)> {
            let (a, b) = v.split_once("..").ok_or("--base-without F..G")?;
            Ok((a.parse()?, b.parse()?))
        })
        .transpose()?;
    let (base, query) = (Map::read(base)?, Map::read(query)?);
    let within = |file: &str, from: Option<f64>, to: Option<f64>| {
        let n = number_of(file).map_or(0.0, |n| n as f64);
        from.is_none_or(|v| n >= v) && to.is_none_or(|v| n <= v)
    };
    let (from, to) = (number("base-from")?, number("base-to")?);
    let base_frames: Vec<&MapFrame> = base
        .frames
        .iter()
        .filter(|f| within(&f.file, from, to))
        .filter(|f| !without.is_some_and(|(a, b)| within(&f.file, Some(a), Some(b))))
        .collect();
    let (from, to) = (number("query-from")?, number("query-to")?);
    let asked: Vec<&MapFrame> = query
        .frames
        .iter()
        .filter(|f| within(&f.file, from, to))
        .step_by(step)
        .collect();
    if base_frames.is_empty() || asked.is_empty() {
        return Err("no frames to match".into());
    }

    // What each base frame sees, and one VLAD for it: over the whole sphere,
    // so it does not change when the camera turns.
    let seen: Vec<Vec<u32>> = base_frames.par_iter().map(|f| base.landmarks(f)).collect();
    let total: usize = seen.iter().map(Vec::len).sum();
    let sample: Vec<Vec<f32>> = seen
        .iter()
        .flatten()
        .step_by((total / 100_000).max(1))
        .map(|&i| base.descriptor(i))
        .collect();
    let refs: Vec<&[f32]> = sample.iter().map(Vec::as_slice).collect();
    let vocab =
        Vocabulary::build(&refs, 64, 10, 7).ok_or("too few landmarks in the earlier round")?;
    let global = |map: &Map, ids: &[u32]| -> Vec<f32> {
        let some: Vec<Vec<f32>> = ids.iter().step_by(4).map(|&i| map.descriptor(i)).collect();
        vlad(&some, &vocab)
    };
    let globals: Vec<Vec<f32>> = seen.par_iter().map(|ids| global(&base, ids)).collect();

    let rig = GeneralizedCameraRig::new(
        query
            .sensor_from_rig
            .iter()
            .map(|s| RigSensor {
                camera: query.camera.clone(),
                sensor_from_rig: s.clone(),
            })
            .collect(),
    )
    .ok_or("bad rig")?;
    let ctx = GpuContext::new()?;
    let matcher = GpuMatcher::new(&ctx);
    let mut hits: Vec<Option<Hit>> = Vec::with_capacity(asked.len());
    for chunk in asked.chunks(16) {
        let mut work = Vec::with_capacity(chunk.len());
        for frame in chunk {
            let own = global(&query, &query.landmarks(frame));
            let mut order: Vec<(f32, usize)> = globals
                .par_iter()
                .enumerate()
                .map(|(i, g)| (g.iter().zip(&own).map(|(a, b)| a * b).sum(), i))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0));
            order.truncate(retrieve);
            // The query's faces, then the base frames.
            let sets: Vec<Vec<Vec<f32>>> = frame
                .seen
                .par_iter()
                .map(|face| face.iter().map(|s| query.descriptor(s.1)).collect())
                .chain(
                    order
                        .par_iter()
                        .map(|&(_, b)| seen[b].iter().map(|&i| base.descriptor(i)).collect()),
                )
                .collect();
            let refs: Vec<&[Vec<f32>]> = sets.iter().map(Vec::as_slice).collect();
            let pairs: Vec<(usize, usize)> = (0..order.len())
                .flat_map(|m| (0..FACES).map(move |k| (k, FACES + m)))
                .filter(|&(a, b)| !refs[a].is_empty() && !refs[b].is_empty())
                .collect();
            let mut all: Vec<(u32, GeneralizedCorrespondence2D3D)> = Vec::new();
            if !pairs.is_empty() {
                let bank = FeatureBank::upload(&ctx, &refs)?;
                let found = matcher.match_pairs(&ctx, &bank, &pairs, Some(0.8), true)?;
                let mut known = HashSet::new();
                for (&(k, m), matches) in pairs.iter().zip(&found) {
                    let ids = &seen[order[m - FACES].1];
                    for d in matches {
                        let id = ids[d.train_index];
                        if known.insert((k, d.query_index, id)) {
                            all.push((
                                id,
                                GeneralizedCorrespondence2D3D {
                                    sensor_index: k,
                                    point2d: frame.seen[k][d.query_index].0,
                                    point3d: base.points[id as usize],
                                    confidence: None,
                                },
                            ));
                        }
                    }
                }
            }
            work.push(all);
        }
        hits.par_extend(work.par_iter().map(|all| solve(&rig, all)));
        println!("  {} of {} frames", hits.len(), asked.len());
    }

    // The frames vote.
    let mut votes: Vec<Vote> = Vec::new();
    let mut voter: Vec<usize> = Vec::new();
    for (i, (h, frame)) in hits.iter().zip(&asked).enumerate() {
        let Some(h) = h.as_ref().filter(|h| h.inliers >= MIN_INLIERS) else {
            continue;
        };
        let world_from_rig = h.pose.inverse();
        votes.push(Vote {
            transform: world_from_rig.compose(&frame.rig_from_world),
            in_query: frame.rig_from_world.inverse().translation,
            in_base: world_from_rig.translation,
        });
        voter.push(i);
    }
    let placement = agree(&votes);
    let mut agrees = vec![false; asked.len()];
    for &v in placement.iter().flat_map(|p| &p.agreeing) {
        agrees[voter[v]] = true;
    }
    let len = ((STRETCH_S / (seconds * step as f64)).round() as usize).max(5);
    let (share, start) = best_stretch(&agrees, len);
    let good = agrees.iter().filter(|a| **a).count();
    let stray = 1.0 - good as f64 / votes.len().max(1) as f64;
    let mut reasons: Vec<&str> = Vec::new();
    if votes.is_empty() {
        reasons.push("nothing_recognized");
    } else {
        if share < STRETCH_SHARE {
            reasons.push("no_solid_stretch");
        }
        if stray > MAX_STRAY {
            reasons.push("frames_disagree");
        }
    }
    let scale = placement.as_ref().and_then(|p| {
        let pairs: Vec<_> = p
            .agreeing
            .iter()
            .map(|&v| (votes[v].in_query, votes[v].in_base))
            .collect();
        fit_scale(&pairs)
    });
    let num = |v: Option<f64>| match v {
        Some(v) if v.is_finite() => format!("{v:.6}"),
        _ => "null".into(),
    };
    let mut json = String::from("{\n  \"schema\": \"visloc.round-match/v1\",\n");
    writeln!(json, "  \"accepted\": {},", reasons.is_empty())?;
    let quoted: Vec<String> = reasons.iter().map(|r| format!("\"{r}\"")).collect();
    writeln!(json, "  \"reasons\": [{}],", quoted.join(", "))?;
    match &placement {
        Some(p) => {
            let (q, t) = (p.transform.rotation.quaternion(), p.transform.translation);
            writeln!(
                json,
                "  \"base_from_query\": {{ \"rotation\": [{}, {}, {}, {}], \
                 \"translation\": [{}, {}, {}] }},",
                q.w, q.i, q.j, q.k, t.x, t.y, t.z
            )?;
        }
        None => json.push_str("  \"base_from_query\": null,\n"),
    }
    writeln!(json, "  \"base_per_query_scale\": {},", num(scale))?;
    writeln!(
        json,
        "  \"rms_m\": {},",
        num(placement.as_ref().map(|p| p.rms_m))
    )?;
    writeln!(json, "  \"frames\": {},", asked.len())?;
    writeln!(json, "  \"localized\": {},", votes.len())?;
    writeln!(json, "  \"agreeing\": {good},")?;
    writeln!(
        json,
        "  \"best_stretch\": {{ \"frames\": {len}, \"share\": {share:.3}, \"first\": {:?} }},",
        asked[start].file
    )?;
    json.push_str("  \"each\": [\n");
    let mut vote_of: HashMap<usize, &Vote> = HashMap::new();
    for (&i, v) in voter.iter().zip(&votes) {
        vote_of.insert(i, v);
    }
    for (i, frame) in asked.iter().enumerate() {
        let off = vote_of.get(&i).and_then(|v| {
            let p = placement.as_ref()?;
            Some((apply(&p.transform, &v.in_query) - v.in_base).norm())
        });
        writeln!(
            json,
            "    {{ \"file\": {:?}, \"inliers\": {}, \"agrees\": {}, \"off_m\": {} }}{}",
            frame.file,
            hits[i].as_ref().map_or(0, |h| h.inliers),
            agrees[i],
            num(off),
            if i + 1 < asked.len() { "," } else { "" }
        )?;
    }
    json.push_str("  ]\n}\n");
    std::fs::write(out, json).map_err(|e| format!("{}: {e}", out.display()))?;
    println!(
        "{}: {} of {} frames localized, {good} agree (rms {} m), best {len} frames in a row {:.0} %, \
         scale {}, {:.0} s: {}",
        out.display(),
        votes.len(),
        asked.len(),
        num(placement.map(|p| p.rms_m)),
        100.0 * share,
        num(scale),
        t.elapsed().as_secs_f64(),
        if reasons.is_empty() {
            "accepted".to_owned()
        } else {
            format!("not accepted ({})", reasons.join(", "))
        }
    );
    Ok(())
}

const USAGE: &str = "usage: insv_rounds map RUN OUT.map [--frames DIR --video V --lens-dir DIR]\n\
                     \x20      insv_rounds match BASE.map QUERY.map OUT.json [options]";

fn main() -> Res<()> {
    let (mut plain, mut args) = (Vec::new(), HashMap::new());
    let known = [
        "frames",
        "video",
        "lens-dir",
        "seconds-per-frame",
        "retrieve",
        "query-step",
        "query-from",
        "query-to",
        "base-from",
        "base-to",
        "base-without",
    ];
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.strip_prefix("--") {
            Some(name) if known.contains(&name) => {
                let value = it.next().ok_or_else(|| format!("{a} needs a value"))?;
                args.insert(name.to_owned(), value);
            }
            Some(_) => return Err(format!("unknown {a}\n{USAGE}").into()),
            None => plain.push(PathBuf::from(a)),
        }
    }
    match plain.iter().map(PathBuf::as_path).collect::<Vec<_>>()[..] {
        [mode, run, out] if mode == Path::new("map") => make_map(run, out, &args),
        [mode, base, query, out] if mode == Path::new("match") => {
            match_rounds(base, query, out, &args)
        }
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(yaw: f64) -> UnitQuaternion<f64> {
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw)
    }

    fn vote(t: &SE3, c: Vector3<f64>) -> Vote {
        Vote {
            transform: t.clone(),
            in_query: c,
            in_base: apply(t, &c),
        }
    }

    /// Eight frames that agree win over four scattered ones, and the result
    /// is refused when most frames disagree.
    #[test]
    fn frames_vote_on_the_placement() {
        let right = SE3 {
            rotation: turn(0.7),
            translation: Vector3::new(3.0, -2.0, 0.1),
        };
        let mut votes: Vec<Vote> = (0..8)
            .map(|i| vote(&right, Vector3::new(i as f64, 0.5 * i as f64, 1.9)))
            .collect();
        let stray = |i: usize| {
            let t = SE3 {
                rotation: turn(i as f64),
                translation: Vector3::new(10.0 * i as f64, 0.0, 0.0),
            };
            vote(&t, Vector3::new(1.0, i as f64, 1.9))
        };
        votes.extend((1..5).map(stray));
        let p = agree(&votes).unwrap();
        assert_eq!(p.agreeing, (0..8).collect::<Vec<_>>());
        assert!((p.transform.translation - right.translation).norm() < 1e-9);
        assert!(p.transform.rotation.angle_to(&right.rotation) < 1e-6);
    }

    /// A storey that is not in the map: a third of the frames agree, spread
    /// out, and that is no stretch. A real overlap at the end of a round is.
    #[test]
    fn scattered_agreement_is_no_stretch() {
        let scattered: Vec<bool> = (0..60).map(|i| i % 3 == 0).collect();
        assert!(best_stretch(&scattered, 20).0 < 0.5);
        let mut end = vec![false; 100];
        end[78..].fill(true);
        assert_eq!(best_stretch(&end, 20), (1.0, 78));
        // Four good frames are not a good stretch of twenty.
        assert_eq!(best_stretch(&[true; 4], 20), (0.2, 0));
    }

    #[test]
    fn scale_needs_a_walk() {
        let walk = |step: f64| -> Vec<_> {
            (0..9)
                .map(|i| {
                    let p = Vector3::new(step * i as f64, step * (i % 3) as f64, 1.9);
                    (p, 1.02 * (turn(0.4) * p))
                })
                .collect()
        };
        assert!((fit_scale(&walk(1.0)).unwrap() - 1.02).abs() < 1e-9);
        assert_eq!(fit_scale(&walk(0.05)), None);
    }

    #[test]
    fn the_typical_descriptor_is_not_the_odd_one() {
        let mut odd = [10u8; DIM];
        odd[0] = 200;
        assert_ne!(most_typical(&[odd, [10; DIM], [11; DIM], [10; DIM]]), 0);
    }

    #[test]
    fn a_map_survives_its_file() {
        let pose = SE3 {
            rotation: turn(0.3),
            translation: Vector3::new(1.0, 2.0, 3.0),
        };
        let mut seen = vec![Vec::new(); FACES];
        seen[7].push((Point2::new(12.5, 700.25), 1));
        let map = Map {
            camera: Camera::pinhole(1, 1549, 1549, 774.5, 774.5, 774.5, 774.5),
            sensor_from_rig: vec![pose.clone(); FACES],
            points: vec![Point3::new(0.5, 1.0, -2.0), Point3::new(3.0, 0.25, 8.0)],
            descriptors: (0..2 * DIM).map(|i| i as u8).collect(),
            frames: vec![MapFrame {
                file: "000015.jpg".into(),
                rig_from_world: pose,
                seen,
            }],
        };
        let dir = std::env::temp_dir().join(format!("insv_rounds_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.map");
        map.write(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let back = Map::read(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(back.points, map.points);
        assert_eq!(back.descriptors, map.descriptors);
        assert_eq!(back.camera, map.camera);
        assert_eq!(back.frames[0].file, "000015.jpg");
        assert_eq!(back.frames[0].seen, map.frames[0].seen);
        assert!(
            back.frames[0]
                .rig_from_world
                .rotation
                .angle_to(&map.frames[0].rig_from_world.rotation)
                < 1e-12
        );
        assert_eq!(back.landmarks(&back.frames[0]), vec![1]);
        // Cut short, or not a map.
        assert!(Map::parse(&bytes[..bytes.len() - 1]).is_err());
        assert!(Map::parse(b"PNG").is_err());
        assert_eq!(number_of("000015.jpg"), Some(15));
    }

    /// Two lenses 3 cm apart, half the matches wrong: the pose comes out.
    #[test]
    fn a_frame_finds_its_pose_among_wrong_matches() {
        let camera = Camera::pinhole(1, 1549, 1549, 774.5, 774.5, 774.5, 774.5);
        let back = SE3 {
            rotation: UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI),
            translation: Vector3::new(0.0, 0.0, -0.032),
        };
        let sensors = [SE3::identity(), back];
        let rig = GeneralizedCameraRig::new(
            sensors
                .iter()
                .map(|s| RigSensor {
                    camera: camera.clone(),
                    sensor_from_rig: s.clone(),
                })
                .collect(),
        )
        .unwrap();
        let truth = SE3 {
            rotation: UnitQuaternion::from_euler_angles(0.2, -0.8, 1.9),
            translation: Vector3::new(4.0, -1.0, 7.0),
        };
        let mut state = 5u32;
        let mut random = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f64 / (1u32 << 24) as f64
        };
        let mut all = Vec::new();
        for i in 0..400usize {
            let k = i % 2;
            let pixel = Point2::new(1500.0 * random() + 20.0, 1500.0 * random() + 20.0);
            let depth = 1.0 + 8.0 * random();
            let ray = Vector3::new((pixel.x - 774.5) / 774.5, (pixel.y - 774.5) / 774.5, 1.0);
            let world = sensors[k].compose(&truth).inverse();
            let mut point = apply(&world, &(depth * ray));
            if i % 4 < 2 {
                point += 5.0 * Vector3::new(random() - 0.5, random() - 0.5, random() - 0.5);
            }
            all.push((
                i as u32,
                GeneralizedCorrespondence2D3D {
                    sensor_index: k,
                    point2d: pixel,
                    point3d: Point3::from(point),
                    confidence: None,
                },
            ));
        }
        let hit = solve(&rig, &all).unwrap();
        assert!((200..230).contains(&hit.inliers), "{}", hit.inliers);
        assert!((hit.pose.inverse().translation - truth.inverse().translation).norm() < 0.005);
        assert!(hit.pose.rotation.angle_to(&truth.rotation) < 0.002);
    }
}
