//! IMU and video frame times from an Insta360 `.insv` file's trailer.
//!
//! The camera appends a trailer to the MP4: it ends with the ASCII magic
//! `8db42d694ccc418790edff439fe026bf`, preceded by the version (u32) and the
//! trailer's size (u32), all little-endian. Just before that 72-byte footer
//! sits an index record (6-byte header `format u8, id u8, size u32` after its
//! data) whose entries `id u16, size u32, offset u32` (offset from the
//! trailer's start) locate the other records. Two are read here:
//! - id 3, the IMU: per sample a u64 timestamp in microseconds and six i16
//!   counts in offset binary (sign bit flipped), accelerometer then gyro in
//!   one sensor frame, at the X5's 1024 counts per g and 16.4 counts per
//!   deg/s (docs/insta360_imu_scale.md; checked on an X5, firmware v1.11.6).
//! - id 4, exposure: per captured frame a u64 timestamp in microseconds (the
//!   IMU's clock) and the exposure time as f64 seconds. The camera starts
//!   capturing before the video does: on an X5 the record holds 23 or 24
//!   frames (5.7K) or 5 (8K) before the video's first frame, and a few
//!   after its last.
//!
//! The metadata record (id 0x101) is a protobuf message whose field 24 is
//! the first video frame's timestamp, equal to one of the exposure record's
//! (checked on 14 X5 clips, `.insv` and `.mp4`, 5.7K and 8K). Times are
//! returned in seconds from that frame, so video frame `n` (ffmpeg's frame
//! number, counted from 0) is at [`InsvTelemetry::video_frame_time`]`(n)`.
//! Without the field, times count from the exposure record's first frame
//! and the video frames' times are unknown. Only the file's end is read, so
//! the trailer alone (its last bytes) also works.
//!
//! The metadata record (id 0x101) also holds each lens's factory
//! calibration as `_`-separated text ([`InsvLens`]; docs/insta360_lens.md).
//! An `.insp` photo carries the same strings in its trailer, whose index
//! differs; [`read_insta360_lenses`] reads them from either.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use nalgebra::Vector3;

use crate::imu_csv::{
    ImuCsv, INSTA360_ACCEL_COUNTS_PER_G, INSTA360_GYRO_COUNTS_PER_DPS, STANDARD_GRAVITY,
};

pub const INSV_MAGIC: &[u8; 32] = b"8db42d694ccc418790edff439fe026bf";
const FOOTER_LEN: usize = 72;
const RECORD_IMU: u16 = 3;
const RECORD_EXPOSURE: u16 = 4;
const RECORD_METADATA: u16 = 0x101;
/// The metadata message's field with the first video frame's timestamp
/// (microseconds, the exposure record's clock).
const METADATA_FIRST_FRAME_US: u64 = 24;
/// The metadata message's fields with the camera's serial number and its
/// firmware version (text; e.g. "v1.14.21_build1" on an X5).
const METADATA_SERIAL: u64 = 1;
const METADATA_FIRMWARE: u64 = 3;

/// What [`read_insv_telemetry`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct InsvTelemetry {
    /// The camera model in the metadata record (e.g. "Insta360 X5"), if found.
    pub camera: Option<String>,
    /// The camera's serial number in the metadata record, if found: which
    /// camera a lens calibration belongs to (docs/insta360_lens.md).
    pub serial: Option<String>,
    /// The camera's firmware version in the metadata record, if found.
    pub firmware: Option<String>,
    /// IMU samples, seconds from the first video frame, rad/s and m/s².
    pub imu: ImuCsv,
    /// Each captured frame's timestamp (the exposure record), seconds from
    /// the first video frame; frames captured before it are negative.
    pub frame_times: Vec<f64>,
    /// Each captured frame's exposure time, seconds.
    pub exposure: Vec<f64>,
    /// The index in `frame_times` of the video's first frame, from the
    /// metadata; `None` when the metadata does not give it (times then count
    /// from `frame_times[0]`).
    pub first_video_frame: Option<usize>,
    /// The lenses' calibration, front lens (the first video stream) first;
    /// empty when the metadata has none in the layout [`InsvLens`] reads.
    pub lenses: Vec<InsvLens>,
}

/// One lens's factory calibration from the metadata record, in the pixels of
/// the calibration's full-resolution lens image (5376 square on an X5).
///
/// The unified (Mei) model: a ray `(x, y, z)` in the lens frame (x right,
/// y down, z along the optical axis) goes to `(x, y) / (z + xi |ray|)`,
/// then radial distortion `1 + k1 r² + k2 r⁴ + k3 r⁶` and tangential
/// `p1, p2` (OpenCV's), then `fx, fy, cx, cy`. The video's lens image is
/// the square around `(cx, cy)` that spans the 200° image circle
/// (`circle_radius`) edge to edge, scaled to the video's size: checked on
/// an X5's 8K video against the image circle's black edge, perspective
/// views made from the frames, and the two lenses' overlap. At 5.7K the
/// image circle overflows the lens image and the scale is about 2 % off;
/// a calibration from the video fixes it (docs/insta360_lens.md).
#[derive(Debug, Clone, PartialEq)]
pub struct InsvLens {
    pub xi: f64,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub radial: [f64; 3],
    pub tangential: [f64; 2],
    /// The radius of the 200° image circle.
    pub circle_radius: f64,
    /// The lens's orientation on the camera as recorded (three angles in
    /// degrees; their convention is not decoded).
    pub angles: [f64; 3],
    /// The lens's position on the camera as recorded (metres; the back lens
    /// sits about 3 cm behind the front one).
    pub translation: [f64; 3],
    /// The calibration image's width and height: the two lens images side
    /// by side (10752 x 5376 on an X5). An `.insp` photo is that image.
    pub image_size: [f64; 2],
}

#[derive(Debug, thiserror::Error)]
pub enum InsvError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}: no Insta360 trailer (magic missing)")]
    NoTrailer { path: PathBuf },
    #[error("{path}: invalid Insta360 trailer: {message}")]
    Invalid { path: PathBuf, message: String },
}

/// Whether the file ends in an Insta360 trailer (its magic), whatever its
/// extension: the camera writes the same trailer to an `.insv` and to an
/// `.mp4` (an X5 clip started over the OSC API is an `.mp4`). Reads only the
/// file's last 32 bytes; `false` for files shorter than the footer.
pub fn has_insta360_trailer(path: &Path) -> std::io::Result<bool> {
    let mut file = File::open(path)?;
    if file.metadata()?.len() < FOOTER_LEN as u64 {
        return Ok(false);
    }
    let mut magic = [0u8; 32];
    file.seek(SeekFrom::End(-32))?;
    file.read_exact(&mut magic)?;
    Ok(&magic == INSV_MAGIC)
}

impl InsvTelemetry {
    /// Video frame `n`'s time (ffmpeg's frame number from 0), seconds from
    /// the first video frame on the IMU's clock: `None` when the metadata
    /// does not say which captured frame the video starts at, or `n` is out
    /// of the exposure record.
    pub fn video_frame_time(&self, n: i64) -> Option<f64> {
        let k = self.first_video_frame? as i64 + n;
        if n < 0 || k < 0 {
            return None;
        }
        self.frame_times.get(k as usize).copied()
    }

    /// The number of video frames the exposure record times (it may run a
    /// few past the video's last); 0 without [`Self::first_video_frame`].
    pub fn video_frames_timed(&self) -> usize {
        self.first_video_frame
            .map_or(0, |k| self.frame_times.len().saturating_sub(k))
    }
}

/// Reads the IMU and the video frame times from an `.insv` file's trailer.
pub fn read_insv_telemetry(path: &Path) -> Result<InsvTelemetry, InsvError> {
    parse_trailer(&read_trailer(path)?, path)
}

/// The lenses' factory calibration from an Insta360 file's trailer: an
/// `.insv` video or an `.insp` photo. The calibration strings are looked
/// for in the whole trailer, so a photo's differently indexed trailer reads
/// too. Empty when there are none in the layout [`InsvLens`] reads.
pub fn read_insta360_lenses(path: &Path) -> Result<Vec<InsvLens>, InsvError> {
    Ok(parse_lenses(&String::from_utf8_lossy(&read_trailer(path)?)))
}

/// The file's trailer: its last `size` bytes, footer included.
fn read_trailer(path: &Path) -> Result<Vec<u8>, InsvError> {
    let io = |source| InsvError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut file = File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    if len < FOOTER_LEN as u64 {
        return Err(InsvError::NoTrailer {
            path: path.to_path_buf(),
        });
    }
    let mut footer = [0u8; FOOTER_LEN];
    file.seek(SeekFrom::End(-(FOOTER_LEN as i64))).map_err(io)?;
    file.read_exact(&mut footer).map_err(io)?;
    if &footer[40..] != INSV_MAGIC {
        return Err(InsvError::NoTrailer {
            path: path.to_path_buf(),
        });
    }
    let size = u32::from_le_bytes(footer[32..36].try_into().unwrap()) as u64;
    if size > len || (size as usize) < FOOTER_LEN + 6 {
        return Err(invalid(
            path,
            format!("trailer size {size} for a {len}-byte file"),
        ));
    }
    let mut trailer = vec![0u8; size as usize];
    file.seek(SeekFrom::End(-(size as i64))).map_err(io)?;
    file.read_exact(&mut trailer).map_err(io)?;
    Ok(trailer)
}

fn invalid(path: &Path, message: String) -> InsvError {
    InsvError::Invalid {
        path: path.to_path_buf(),
        message,
    }
}

/// Parses a trailer (the file's last `size` bytes, footer included).
pub fn parse_trailer(trailer: &[u8], path: &Path) -> Result<InsvTelemetry, InsvError> {
    let records = trailer_records(trailer).map_err(|m| invalid(path, m))?;
    let find = |id: u16| {
        records
            .iter()
            .find(|(r, _)| *r == id)
            .map(|(_, data)| *data)
    };
    let exposure =
        find(RECORD_EXPOSURE).ok_or_else(|| invalid(path, "no exposure record".into()))?;
    if exposure.len() % 16 != 0 || exposure.is_empty() {
        return Err(invalid(
            path,
            format!("exposure record of {} bytes", exposure.len()),
        ));
    }
    let frames: Vec<(u64, f64)> = exposure
        .chunks_exact(16)
        .map(|c| {
            (
                u64::from_le_bytes(c[..8].try_into().unwrap()),
                f64::from_le_bytes(c[8..].try_into().unwrap()),
            )
        })
        .collect();
    let metadata_bytes = find(RECORD_METADATA);
    let first_video_frame = metadata_bytes
        .and_then(|m| protobuf_varint(m, METADATA_FIRST_FRAME_US))
        .and_then(|us| frames.iter().position(|&(t, _)| t == us));
    let origin = frames[first_video_frame.unwrap_or(0)].0;
    let seconds = |us: u64| (us as f64 - origin as f64) * 1e-6;

    let raw = find(RECORD_IMU).ok_or_else(|| invalid(path, "no IMU record".into()))?;
    if raw.len() % 20 != 0 || raw.is_empty() {
        return Err(invalid(
            path,
            format!(
                "IMU record of {} bytes is not 20-byte int16 samples",
                raw.len()
            ),
        ));
    }
    let count = |c: &[u8]| (u16::from_le_bytes([c[0], c[1]]) ^ 0x8000) as i16 as f64;
    let gyro_scale = (1.0 / INSTA360_GYRO_COUNTS_PER_DPS).to_radians();
    let accel_scale = STANDARD_GRAVITY / INSTA360_ACCEL_COUNTS_PER_G;
    let mut imu = ImuCsv::default();
    for s in raw.chunks_exact(20) {
        imu.time
            .push(seconds(u64::from_le_bytes(s[..8].try_into().unwrap())));
        let v: Vec<f64> = s[8..].chunks_exact(2).map(count).collect();
        imu.accel.push(Vector3::new(v[0], v[1], v[2]) * accel_scale);
        imu.gyro.push(Vector3::new(v[3], v[4], v[5]) * gyro_scale);
    }
    let metadata = metadata_bytes.map(String::from_utf8_lossy);
    let camera = metadata.as_deref().and_then(|text| {
        let start = text.find("Insta360")?;
        let name: String = text[start..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == ' ')
            .collect();
        Some(name.trim().to_string())
    });
    Ok(InsvTelemetry {
        camera,
        serial: metadata_bytes.and_then(|m| protobuf_text(m, METADATA_SERIAL)),
        firmware: metadata_bytes.and_then(|m| protobuf_text(m, METADATA_FIRMWARE)),
        imu,
        frame_times: frames.iter().map(|&(t, _)| seconds(t)).collect(),
        exposure: frames.iter().map(|&(_, e)| e).collect(),
        first_video_frame,
        lenses: metadata.as_deref().map(parse_lenses).unwrap_or_default(),
    })
}

/// A top-level field's value in a protobuf message: a varint, or the bytes
/// of a length-delimited field.
enum ProtobufValue<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

/// The first value of top-level field `field` in a protobuf message, if it
/// is a varint or length-delimited; `None` if it is missing, or the message
/// does not parse up to it.
fn protobuf_field(message: &[u8], field: u64) -> Option<ProtobufValue<'_>> {
    fn varint(b: &[u8], i: &mut usize) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let c = *b.get(*i)?;
            *i += 1;
            v |= u64::from(c & 0x7f) << shift;
            if c < 0x80 {
                return Some(v);
            }
        }
        None
    }
    let mut i = 0;
    while i < message.len() {
        let key = varint(message, &mut i)?;
        let (number, wire) = (key >> 3, key & 7);
        match wire {
            0 => {
                let v = varint(message, &mut i)?;
                if number == field {
                    return Some(ProtobufValue::Varint(v));
                }
            }
            1 => i += 8,
            2 => {
                let len = usize::try_from(varint(message, &mut i)?).ok()?;
                let bytes = message.get(i..i.checked_add(len)?)?;
                if number == field {
                    return Some(ProtobufValue::Bytes(bytes));
                }
                i += len;
            }
            5 => i += 4,
            _ => return None,
        }
    }
    None
}

/// The first varint of top-level field `field` in a protobuf message.
fn protobuf_varint(message: &[u8], field: u64) -> Option<u64> {
    match protobuf_field(message, field)? {
        ProtobufValue::Varint(v) => Some(v),
        ProtobufValue::Bytes(_) => None,
    }
}

/// Top-level field `field` of a protobuf message as text: printable ASCII,
/// trimmed, not empty.
fn protobuf_text(message: &[u8], field: u64) -> Option<String> {
    let ProtobufValue::Bytes(bytes) = protobuf_field(message, field)? else {
        return None;
    };
    let text = std::str::from_utf8(bytes).ok()?.trim();
    (!text.is_empty() && text.bytes().all(|b| b.is_ascii_graphic() || b == b' '))
        .then(|| text.to_string())
}

/// The lenses in the metadata's text: the unified-model string
/// `2_` then per lens `xi_fx_fy_cx_cy_` three angles, three translations,
/// `k1_k2_k3_p1_p2_` and the calibration image's width, height and a code
/// (19 fields; then one more field), and the image circles' radii from the
/// string after a letter and `2_` (`p2_` or `n2_` on X5s, `q2_` on a One
/// RS 1-Inch; per lens `radius_cx_cy_` three angles), matched by centre.
fn parse_lenses(text: &str) -> Vec<InsvLens> {
    const PER_LENS: usize = 19;
    let runs = || {
        text.split(|c: char| !c.is_ascii_graphic())
            .filter(|r| r.len() > 20)
    };
    let numbers = |s: &str| -> Option<Vec<f64>> { s.split('_').map(|t| t.parse().ok()).collect() };
    // Every `<letter>2_` string's per-lens `radius cx cy`, in order; a lens
    // takes the first centred within 1% of the radius of its own centre (an
    // X5's circles share the lenses' centres, a One RS 1-Inch's sit up to
    // 4 px off).
    let circles: Vec<[f64; 3]> = runs()
        .flat_map(|r| {
            r.match_indices("2_").filter_map(move |(i, _)| {
                if !r[..i].ends_with(|c: char| c.is_ascii_alphabetic()) {
                    return None;
                }
                // The leading numbers: a One RS 1-Inch's string runs on into
                // a printable byte (`…_3134H`).
                let v: Vec<f64> = r[i + 2..]
                    .split('_')
                    .map_while(|t| t.parse().ok())
                    .collect();
                (v.len() >= 12).then(|| [[v[0], v[1], v[2]], [v[6], v[7], v[8]]])
            })
        })
        .flatten()
        .collect();
    // The string may follow a printable length byte of the record's framing.
    let Some(v) = runs().find_map(|r| {
        r.match_indices("2_").find_map(|(i, _)| {
            if r[..i].ends_with(|c: char| c.is_ascii_digit() || c == '.' || c == '-') {
                return None;
            }
            let v = numbers(&r[i..])?;
            (v.len() == 2 + 2 * PER_LENS).then_some(v)
        })
    }) else {
        return Vec::new();
    };
    let lenses: Option<Vec<InsvLens>> = (0..2)
        .map(|i| {
            let b = &v[1 + i * PER_LENS..1 + (i + 1) * PER_LENS];
            let (cx, cy) = (b[3], b[4]);
            let circle = circles
                .iter()
                .find(|c| (c[1] - cx).hypot(c[2] - cy) < 0.01 * c[0])?;
            Some(InsvLens {
                xi: b[0],
                fx: b[1],
                fy: b[2],
                cx,
                cy,
                angles: [b[5], b[6], b[7]],
                translation: [b[8], b[9], b[10]],
                radial: [b[11], b[12], b[13]],
                tangential: [b[14], b[15]],
                circle_radius: circle[0],
                image_size: [b[16], b[17]],
            })
        })
        .collect();
    lenses.unwrap_or_default()
}

/// `(id, data)` of every record in the trailer's index.
fn trailer_records(trailer: &[u8]) -> Result<Vec<(u16, &[u8])>, String> {
    let n = trailer.len();
    if n < FOOTER_LEN + 6 || &trailer[n - 32..] != INSV_MAGIC {
        return Err("magic missing".into());
    }
    let header = &trailer[n - FOOTER_LEN - 6..n - FOOTER_LEN];
    let index_len = u32::from_le_bytes(header[2..6].try_into().unwrap()) as usize;
    let end = n - FOOTER_LEN - 6;
    let index = trailer
        .get(
            end.checked_sub(index_len)
                .ok_or("index record past the trailer's start")?..end,
        )
        .ok_or("index record out of range")?;
    let mut out = Vec::new();
    for e in index.chunks_exact(10) {
        let id = u16::from_le_bytes([e[0], e[1]]);
        let size = u32::from_le_bytes(e[2..6].try_into().unwrap()) as usize;
        let offset = u32::from_le_bytes(e[6..10].try_into().unwrap()) as usize;
        if size == 0 {
            continue;
        }
        let data = trailer
            .get(offset..offset + size)
            .ok_or_else(|| format!("record {id:#x} ({size} bytes at {offset}) out of range"))?;
        out.push((id, data));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A trailer with the given records, laid out as the camera does: the
    /// records, the index record and its header, then the footer.
    fn trailer(records: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut index = Vec::new();
        for (id, data) in records {
            index.extend_from_slice(&id.to_le_bytes());
            index.extend_from_slice(&(data.len() as u32).to_le_bytes());
            index.extend_from_slice(&(body.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        index.extend_from_slice(&[0u8; 10]);
        body.extend_from_slice(&index);
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(&(index.len() as u32).to_le_bytes());
        body.extend_from_slice(&[0u8; 32]);
        let size = (body.len() + 40) as u32;
        body.extend_from_slice(&size.to_le_bytes());
        body.extend_from_slice(&3u32.to_le_bytes());
        body.extend_from_slice(INSV_MAGIC);
        body
    }

    fn offset_binary(v: i16) -> [u8; 2] {
        ((v as u16) ^ 0x8000).to_le_bytes()
    }

    #[test]
    fn reads_imu_and_frame_times() {
        let mut imu = Vec::new();
        for k in 0..3u64 {
            imu.extend_from_slice(&(1_000_000 + 1000 * k).to_le_bytes());
            for v in [0i16, -1024, 0, 164, -328, 0] {
                imu.extend_from_slice(&offset_binary(v));
            }
        }
        let mut exposure = Vec::new();
        for k in 0..4u64 {
            exposure.extend_from_slice(&(1_000_500 + 33_368 * k).to_le_bytes());
            exposure.extend_from_slice(&0.0005f64.to_le_bytes());
        }
        let mut meta = b"\x0a\x0eSERIAL\x12\x0bInsta360 X5\x1a".to_vec();
        meta.extend_from_slice(&[0u8; 4]);
        let data = trailer(&[
            (RECORD_METADATA, meta),
            (RECORD_IMU, imu),
            (RECORD_EXPOSURE, exposure),
        ]);
        let dir = std::env::temp_dir().join(format!("insv_{}.insv", std::process::id()));
        let mut file = vec![0u8; 100]; // stands in for the MP4
        file.extend_from_slice(&data);
        std::fs::write(&dir, &file).unwrap();
        let t = read_insv_telemetry(&dir).unwrap();
        std::fs::remove_file(&dir).unwrap();
        assert_eq!(t.camera.as_deref(), Some("Insta360 X5"));
        assert_eq!(t.frame_times.len(), 4);
        assert!((t.frame_times[1] - 0.033368).abs() < 1e-12);
        assert_eq!(t.exposure[0], 0.0005);
        assert_eq!(t.imu.time.len(), 3);
        assert!((t.imu.time[0] + 0.0005).abs() < 1e-12);
        assert!((t.imu.accel[0].y + STANDARD_GRAVITY).abs() < 1e-12);
        assert!((t.imu.gyro[0].x - 10f64.to_radians()).abs() < 1e-12);
        assert!((t.imu.gyro[0].y + 20f64.to_radians()).abs() < 1e-12);
    }

    /// A protobuf varint.
    fn varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
        out
    }

    #[test]
    fn times_from_the_first_video_frame() {
        // As on an X5: the exposure record starts 2 frames before the video,
        // whose first frame the metadata's field 24 gives.
        let mut imu = Vec::new();
        for k in 0..3u64 {
            imu.extend_from_slice(&(1_000_000 + 1000 * k).to_le_bytes());
            imu.extend_from_slice(&[0u8; 12]);
        }
        let mut exposure = Vec::new();
        for k in 0..6u64 {
            exposure.extend_from_slice(&(1_000_500 + 33_368 * k).to_le_bytes());
            exposure.extend_from_slice(&0.0005f64.to_le_bytes());
        }
        let first = 1_000_500 + 2 * 33_368u64;
        let mut meta = b"\x0a\x06SERIAL\x12\x0bInsta360 X5\x1a\x0fv1.14.21_build1".to_vec();
        meta.extend(varint(7 << 3)); // field 7, varint
        meta.extend(varint(20261202143706));
        meta.extend(varint(25 << 3 | 1)); // field 25, 64-bit
        meta.extend_from_slice(&[0xc0; 8]);
        meta.extend(varint(24 << 3));
        meta.extend(varint(first));
        let t = parse_trailer(
            &trailer(&[
                (RECORD_METADATA, meta),
                (RECORD_IMU, imu),
                (RECORD_EXPOSURE, exposure),
            ]),
            Path::new("x.mp4"),
        )
        .unwrap();
        assert_eq!(t.first_video_frame, Some(2));
        assert_eq!(t.camera.as_deref(), Some("Insta360 X5"));
        assert_eq!(t.serial.as_deref(), Some("SERIAL"));
        assert_eq!(t.firmware.as_deref(), Some("v1.14.21_build1"));
        assert_eq!(t.video_frames_timed(), 4);
        assert_eq!(t.video_frame_time(0), Some(0.0));
        assert!((t.video_frame_time(1).unwrap() - 0.033368).abs() < 1e-12);
        assert!((t.frame_times[0] + 0.066736).abs() < 1e-12);
        assert_eq!(t.video_frame_time(4), None);
        assert_eq!(t.video_frame_time(-1), None);
        // The IMU on the same origin.
        assert!((t.imu.time[0] + 0.067236).abs() < 1e-12);
    }

    #[test]
    fn no_video_frame_times_without_the_field() {
        let mut exposure = Vec::new();
        exposure.extend_from_slice(&1_000_000u64.to_le_bytes());
        exposure.extend_from_slice(&0.0005f64.to_le_bytes());
        let mut imu = 1_000_000u64.to_le_bytes().to_vec();
        imu.extend_from_slice(&[0u8; 12]);
        // Field 24 present but matching no exposure timestamp.
        let mut meta = varint(24 << 3);
        meta.extend(varint(999));
        let t = parse_trailer(
            &trailer(&[
                (RECORD_METADATA, meta),
                (RECORD_IMU, imu),
                (RECORD_EXPOSURE, exposure),
            ]),
            Path::new("x.mp4"),
        )
        .unwrap();
        assert_eq!(t.first_video_frame, None);
        assert_eq!((t.serial.as_deref(), t.firmware.as_deref()), (None, None));
        assert_eq!(t.video_frame_time(0), None);
        assert_eq!(t.frame_times, [0.0]);
    }

    #[test]
    fn protobuf_field_lookup() {
        let mut m = varint(2 << 3 | 2);
        m.extend(varint(3));
        m.extend_from_slice(b"abc");
        m.extend(varint(5 << 3 | 5));
        m.extend_from_slice(&[1, 2, 3, 4]);
        m.extend(varint(24 << 3));
        m.extend(varint(1_802_624_576));
        assert_eq!(protobuf_varint(&m, 24), Some(1_802_624_576));
        assert_eq!(protobuf_varint(&m, 9), None);
        assert_eq!(protobuf_text(&m, 2).as_deref(), Some("abc"));
        assert_eq!(protobuf_varint(&m, 2), None);
        assert_eq!(protobuf_text(&m, 24), None);
        // Text that is not a message ends the walk without a value.
        assert_eq!(protobuf_varint(b"\xff", 24), None);
    }

    #[test]
    fn parses_the_lens_calibration() {
        // The X5's layout with made-up values; a printable byte ('J', a
        // length) right before the unified-model string.
        let text = "\u{a}\u{e}SERIAL\u{12}\u{b}Insta360 X5\u{1a}\u{5}v1.0*\
            p2_2650.000_2700.000_2680.000_0.400_-0.200_89.800_\
            2651.000_8080.000_2675.000_-0.400_-0.200_91.100_10752_5376_11111\u{0}\
            \u{2a}J2_2.000000_4270.000_4271.000_2700.000_2680.000_0.400_-0.200_89.800_\
            0.000000_0.000000_0.000000_0.18_2.08_-3.2_-0.0003_-0.0016_10752_5376_113_\
            2.000000_4274.000_4275.000_8080.000_2675.000_-0.400_-0.200_91.100_\
            -0.001_0.0004_-0.032_0.17_2.1_-3.3_-0.0015_0.0004_10752_5376_113_197632\u{0}";
        let lenses = parse_lenses(text);
        assert_eq!(lenses.len(), 2);
        let (front, back) = (&lenses[0], &lenses[1]);
        assert_eq!((front.xi, front.fx, front.fy), (2.0, 4270.0, 4271.0));
        assert_eq!(
            (front.cx, front.cy, front.circle_radius),
            (2700.0, 2680.0, 2650.0)
        );
        assert_eq!(front.radial, [0.18, 2.08, -3.2]);
        assert_eq!(front.tangential, [-0.0003, -0.0016]);
        assert_eq!(back.cx, 8080.0);
        assert_eq!(back.circle_radius, 2651.0);
        assert_eq!(back.translation, [-0.001, 0.0004, -0.032]);
        assert_eq!(back.angles, [-0.4, -0.2, 91.1]);
        assert_eq!(back.image_size, [10752.0, 5376.0]);
        // Some files write `n2_` instead of `p2_`.
        assert_eq!(parse_lenses(&text.replace("p2_", "n2_")), lenses);
        // Without the circles' string there is no lens image to map to.
        let no_circles = text.replace("p2_", "*2_");
        assert!(parse_lenses(&no_circles).is_empty());
    }

    #[test]
    fn reads_the_lenses_of_a_photo() {
        // An `.insp` (a One RS 1-Inch's layout, values rounded): its strings
        // sit in a record the video index does not use, the circles' after
        // `q2_` and running on into a printable byte, and the photo is the
        // 6528 x 3264 calibration image.
        let text = "v2.0.11_build3*q2_1629.280_1613.220_1613.590_-0.101_-0.670_179.651_\
            1628.330_4873.050_1610.260_-0.049_-0.538_-0.227_6528_3264_3134H\u{0}\
            2_2.014930_2984.350_2983.890_1616.120_1609.790_-0.159_-0.753_179.623_\
            0.000000_0.000000_0.000000_0.2242_-0.2360_-1.0925_0.0017_-0.0010_6528_3264_62_\
            2.014930_2978.770_2978.320_4877.630_1607.470_-0.168_-0.651_-0.215_\
            -0.000179_-0.000198_-0.039961_0.2361_-0.3087_-0.9219_0.0009_-0.0016_6528_3264_62_199680\u{0}";
        let path = std::env::temp_dir().join(format!("insp_{}.insp", std::process::id()));
        let mut file = vec![0xffu8, 0xd8, 0xff, 0xe1]; // stands in for the JPEG
        file.extend_from_slice(&trailer(&[(0x200, text.as_bytes().to_vec())]));
        std::fs::write(&path, &file).unwrap();
        let lenses = read_insta360_lenses(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(lenses.len(), 2);
        assert_eq!(
            (lenses[0].xi, lenses[0].fx, lenses[0].cx),
            (2.01493, 2984.35, 1616.12)
        );
        assert_eq!(lenses[0].circle_radius, 1629.28);
        assert_eq!((lenses[1].cx, lenses[1].circle_radius), (4877.63, 1628.33));
        assert_eq!(lenses[1].image_size, [6528.0, 3264.0]);
    }

    #[test]
    fn finds_the_trailer_whatever_the_extension() {
        let dir = std::env::temp_dir();
        let mp4 = dir.join(format!("insv_trailer_{}.mp4", std::process::id()));
        let mut file = vec![0u8; 100];
        file.extend_from_slice(&trailer(&[(RECORD_METADATA, b"x".to_vec())]));
        std::fs::write(&mp4, &file).unwrap();
        assert!(has_insta360_trailer(&mp4).unwrap());
        let plain = dir.join(format!("insv_plain_{}.mp4", std::process::id()));
        std::fs::write(&plain, vec![1u8; 500]).unwrap();
        assert!(!has_insta360_trailer(&plain).unwrap());
        let short = dir.join(format!("insv_short_{}.csv", std::process::id()));
        std::fs::write(&short, b"0,0,0,0,0,0,9.8\n").unwrap();
        assert!(!has_insta360_trailer(&short).unwrap());
        for p in [mp4, plain, short] {
            std::fs::remove_file(p).unwrap();
        }
    }

    #[test]
    fn reads_the_imu_of_an_mp4_with_a_trailer() {
        // An X5 clip started over the OSC API: an `.mp4` with the trailer.
        let mut imu = Vec::new();
        for k in 0..2u64 {
            imu.extend_from_slice(&(1_000_000 + 1000 * k).to_le_bytes());
            for v in [0i16, -1024, 0, 0, 0, 0] {
                imu.extend_from_slice(&offset_binary(v));
            }
        }
        let mut exposure = Vec::new();
        exposure.extend_from_slice(&1_000_000u64.to_le_bytes());
        exposure.extend_from_slice(&0.0005f64.to_le_bytes());
        let path = std::env::temp_dir().join(format!("insv_osc_{}.mp4", std::process::id()));
        let mut file = vec![0u8; 100];
        file.extend_from_slice(&trailer(&[(RECORD_IMU, imu), (RECORD_EXPOSURE, exposure)]));
        std::fs::write(&path, &file).unwrap();
        let (csv, source) = crate::imu_csv::read_imu_file(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(source.contains("trailer"), "{source}");
        assert_eq!(csv.time.len(), 2);
        assert!((csv.accel[0].y + STANDARD_GRAVITY).abs() < 1e-12);
    }

    #[test]
    fn rejects_a_file_without_trailer() {
        let dir = std::env::temp_dir().join(format!("insv_none_{}.insv", std::process::id()));
        std::fs::write(&dir, vec![1u8; 500]).unwrap();
        let err = read_insv_telemetry(&dir).unwrap_err();
        std::fs::remove_file(&dir).unwrap();
        assert!(matches!(err, InsvError::NoTrailer { .. }));
    }
}
