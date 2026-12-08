//! Pure-Rust, zero-dependency MP4 / fMP4 Dolby Vision container parser.
//!
//! Extracts video track metadata (`dvh1`/`dvhe`/`hev1`/`hvc1`, `hvcC`, `dvcC`/`dvvC`),
//! companion audio track info (`ec-3`/`ac-4`/`mp4a`), full sample index tables
//! (`stts`/`stsc`/`stsz`/`stco`/`co64`/`stss`), and per-sample `NAL_UNSPEC62` RPU units.
//! Gracefully supports partial/progressive MP4 buffers (e.g. HTTP Range head prefixes).

#![forbid(unsafe_code)]

use baka_dovi_core::{DoviConfigRecord, extract_rpu_nalus_from_hvcc_sample};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainerError {
    InvalidBox(String),
    MissingMoov,
    MissingVideoTrack,
    Dovi(baka_dovi_core::DoviError),
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBox(msg) => write!(f, "invalid MP4 box: {msg}"),
            Self::MissingMoov => write!(f, "MP4 stream missing moov box"),
            Self::MissingVideoTrack => {
                write!(f, "MP4 stream contains no HEVC/Dolby Vision video track")
            }
            Self::Dovi(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for ContainerError {}

impl From<baka_dovi_core::DoviError> for ContainerError {
    fn from(value: baka_dovi_core::DoviError) -> Self {
        Self::Dovi(value)
    }
}

pub type Result<T> = std::result::Result<T, ContainerError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleEntry {
    pub index: usize,
    pub offset: u64,
    pub size: u32,
    pub pts: u64,
    pub duration: u32,
    pub is_sync: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompanionAudioInfo {
    pub codec_fourcc: String,
    pub timescale: u32,
    pub sample_count: usize,
}

/// Parsed MP4 Dolby Vision video track index.
#[derive(Debug, Clone)]
pub struct DoviTrack {
    pub sample_entry_fourcc: String,
    pub width: u16,
    pub height: u16,
    pub timescale: u32,
    pub duration: u64,
    pub nal_length_size: usize,
    pub dovi_config: Option<DoviConfigRecord>,
    pub hvcc_bytes: Vec<u8>,
    pub samples: Vec<SampleEntry>,
    pub companion_audio: Vec<CompanionAudioInfo>,
}

impl DoviTrack {
    /// Parse an MP4 buffer (complete file or fast-start head prefix containing `moov`).
    pub fn parse(data: &[u8]) -> Result<Self> {
        let moov = find_top_level_box(data, b"moov").ok_or(ContainerError::MissingMoov)?;
        let mut video_track: Option<DoviTrack> = None;
        let mut audio_tracks = Vec::new();

        for (box_type, body) in iter_boxes(moov) {
            if &box_type != b"trak" {
                continue;
            }
            if let Some(parsed) = parse_trak(body)? {
                match parsed {
                    ParsedTrak::Video(v) if video_track.is_none() => video_track = Some(v),
                    ParsedTrak::Audio(a) => audio_tracks.push(a),
                    _ => {}
                }
            }
        }

        let mut track = video_track.ok_or(ContainerError::MissingVideoTrack)?;
        track.companion_audio = audio_tracks;
        Ok(track)
    }

    /// Return the raw HVCC sample payload if completely resident inside `data`.
    pub fn sample_bytes<'a>(&self, data: &'a [u8], sample: &SampleEntry) -> Option<&'a [u8]> {
        let start = usize::try_from(sample.offset).ok()?;
        let end = start.checked_add(sample.size as usize)?;
        data.get(start..end)
    }

    /// Count how many indexed video samples are completely resident in `data`.
    pub fn resident_sample_count(&self, data: &[u8]) -> usize {
        self.samples
            .iter()
            .filter(|s| self.sample_bytes(data, s).is_some())
            .count()
    }

    /// Extract all `NAL_UNSPEC62` RPU slices from one resident sample.
    pub fn extract_sample_rpus<'a>(&self, data: &'a [u8], sample: &SampleEntry) -> Vec<&'a [u8]> {
        let Some(bytes) = self.sample_bytes(data, sample) else {
            return Vec::new();
        };
        extract_rpu_nalus_from_hvcc_sample(bytes, self.nal_length_size)
    }

    /// Frame rate estimate in fps (if sample durations are present).
    pub fn average_fps(&self) -> Option<f64> {
        if self.timescale == 0 || self.samples.is_empty() || self.duration == 0 {
            return None;
        }
        let secs = self.duration as f64 / self.timescale as f64;
        if secs <= 0.0 {
            None
        } else {
            Some(self.samples.len() as f64 / secs)
        }
    }
}

enum ParsedTrak {
    Video(DoviTrack),
    Audio(CompanionAudioInfo),
}

fn parse_trak(trak: &[u8]) -> Result<Option<ParsedTrak>> {
    let Some(mdia) = find_child_box(trak, b"mdia") else {
        return Ok(None);
    };
    let (timescale, duration) = find_child_box(mdia, b"mdhd")
        .and_then(parse_mdhd)
        .unwrap_or((1000, 0));
    let Some(minf) = find_child_box(mdia, b"minf") else {
        return Ok(None);
    };
    let Some(stbl) = find_child_box(minf, b"stbl") else {
        return Ok(None);
    };
    let Some(stsd) = find_child_box(stbl, b"stsd") else {
        return Ok(None);
    };
    if stsd.len() < 16 {
        return Ok(None);
    }
    let entry_size = read_u32_be(&stsd[8..12]) as usize;
    let entry_fourcc = &stsd[12..16];
    let entry_end = (8 + entry_size).min(stsd.len());
    let entry = &stsd[8..entry_end];

    let is_hevc_video = matches!(entry_fourcc, b"dvh1" | b"dvhe" | b"hev1" | b"hvc1");
    let is_audio = matches!(
        entry_fourcc,
        b"mp4a" | b"ec-3" | b"ac-4" | b"ac-3" | b"fLaC" | b"alac" | b"Opus"
    );

    if is_audio {
        let sample_count = find_child_box(stbl, b"stsz")
            .and_then(|b| (b.len() >= 12).then(|| read_u32_be(&b[8..12]) as usize))
            .unwrap_or(0);
        return Ok(Some(ParsedTrak::Audio(CompanionAudioInfo {
            codec_fourcc: String::from_utf8_lossy(entry_fourcc).into_owned(),
            timescale,
            sample_count,
        })));
    }

    if !is_hevc_video || entry.len() < 86 {
        return Ok(None);
    }

    let width = read_u16_be(&entry[32..34]);
    let height = read_u16_be(&entry[34..36]);

    let mut hvcc_bytes = Vec::new();
    let mut nal_length_size = 4usize;
    let mut dovi_config = None;

    for (child_type, child_body) in iter_boxes(&entry[86..]) {
        if &child_type == b"hvcC" {
            hvcc_bytes = child_body.to_vec();
            if child_body.len() > 21 {
                nal_length_size = ((child_body[21] & 0x03) as usize) + 1;
            }
        } else if &child_type == b"dvcC" || &child_type == b"dvvC" || &child_type == b"dvwC" {
            dovi_config = Some(DoviConfigRecord::parse(child_body)?);
        }
    }

    let samples = build_sample_table(stbl);

    Ok(Some(ParsedTrak::Video(DoviTrack {
        sample_entry_fourcc: String::from_utf8_lossy(entry_fourcc).into_owned(),
        width,
        height,
        timescale,
        duration,
        nal_length_size,
        dovi_config,
        hvcc_bytes,
        samples,
        companion_audio: Vec::new(),
    })))
}

fn parse_mdhd(body: &[u8]) -> Option<(u32, u64)> {
    let version = *body.first()?;
    if version == 0 && body.len() >= 20 {
        let timescale = read_u32_be(&body[12..16]);
        let duration = read_u32_be(&body[16..20]) as u64;
        Some((timescale, duration))
    } else if version == 1 && body.len() >= 32 {
        let timescale = read_u32_be(&body[20..24]);
        let duration = read_u64_be(&body[24..32]);
        Some((timescale, duration))
    } else {
        None
    }
}

fn build_sample_table(stbl: &[u8]) -> Vec<SampleEntry> {
    let sizes = find_child_box(stbl, b"stsz")
        .map(parse_stsz)
        .unwrap_or_default();
    if sizes.is_empty() {
        return Vec::new();
    }
    let chunk_offsets = find_child_box(stbl, b"stco")
        .map(parse_stco)
        .or_else(|| find_child_box(stbl, b"co64").map(parse_co64))
        .unwrap_or_default();
    let stsc = find_child_box(stbl, b"stsc")
        .map(parse_stsc)
        .unwrap_or_default();
    let stts = find_child_box(stbl, b"stts")
        .map(parse_stts)
        .unwrap_or_default();
    let sync_samples: std::collections::HashSet<usize> = find_child_box(stbl, b"stss")
        .map(parse_stss)
        .unwrap_or_default();

    // Expand per-sample durations from stts
    let mut durations = Vec::with_capacity(sizes.len());
    for (count, delta) in stts {
        for _ in 0..count {
            if durations.len() >= sizes.len() {
                break;
            }
            durations.push(delta);
        }
    }

    // Expand sample offsets from stsc + stco/co64
    let mut samples = Vec::with_capacity(sizes.len());
    let mut sample_idx = 0usize;
    let mut pts = 0u64;

    for (entry_i, &(first_chunk, samples_per_chunk)) in stsc.iter().enumerate() {
        let next_first_chunk = stsc
            .get(entry_i + 1)
            .map(|e| e.0)
            .unwrap_or((chunk_offsets.len() as u32) + 1);
        for chunk_1based in first_chunk..next_first_chunk {
            let Some(&chunk_off) = chunk_offsets.get(chunk_1based.saturating_sub(1) as usize)
            else {
                break;
            };
            let mut cur_off = chunk_off;
            for _ in 0..samples_per_chunk {
                if sample_idx >= sizes.len() {
                    break;
                }
                let size = sizes[sample_idx];
                let duration = durations.get(sample_idx).copied().unwrap_or(0);
                let is_sync = sync_samples.is_empty() || sync_samples.contains(&(sample_idx + 1));
                samples.push(SampleEntry {
                    index: sample_idx,
                    offset: cur_off,
                    size,
                    pts,
                    duration,
                    is_sync,
                });
                cur_off = cur_off.saturating_add(size as u64);
                pts = pts.saturating_add(duration as u64);
                sample_idx += 1;
            }
        }
    }

    samples
}

fn parse_stsz(body: &[u8]) -> Vec<u32> {
    if body.len() < 12 {
        return Vec::new();
    }
    let default_size = read_u32_be(&body[4..8]);
    let count = read_u32_be(&body[8..12]) as usize;
    if default_size > 0 {
        return vec![default_size; count.min(2_000_000)];
    }
    let mut out = Vec::with_capacity(count.min(2_000_000));
    let mut pos = 12usize;
    for _ in 0..count {
        if pos + 4 > body.len() {
            break;
        }
        out.push(read_u32_be(&body[pos..pos + 4]));
        pos += 4;
    }
    out
}

fn parse_stco(body: &[u8]) -> Vec<u64> {
    if body.len() < 8 {
        return Vec::new();
    }
    let count = read_u32_be(&body[4..8]) as usize;
    let mut out = Vec::with_capacity(count.min(2_000_000));
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 4 > body.len() {
            break;
        }
        out.push(read_u32_be(&body[pos..pos + 4]) as u64);
        pos += 4;
    }
    out
}

fn parse_co64(body: &[u8]) -> Vec<u64> {
    if body.len() < 8 {
        return Vec::new();
    }
    let count = read_u32_be(&body[4..8]) as usize;
    let mut out = Vec::with_capacity(count.min(2_000_000));
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 8 > body.len() {
            break;
        }
        out.push(read_u64_be(&body[pos..pos + 8]));
        pos += 8;
    }
    out
}

fn parse_stsc(body: &[u8]) -> Vec<(u32, u32)> {
    if body.len() < 8 {
        return Vec::new();
    }
    let count = read_u32_be(&body[4..8]) as usize;
    let mut out = Vec::with_capacity(count.min(2_000_000));
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 12 > body.len() {
            break;
        }
        let first_chunk = read_u32_be(&body[pos..pos + 4]);
        let spc = read_u32_be(&body[pos + 4..pos + 8]);
        out.push((first_chunk, spc));
        pos += 12;
    }
    out
}

fn parse_stts(body: &[u8]) -> Vec<(u32, u32)> {
    if body.len() < 8 {
        return Vec::new();
    }
    let count = read_u32_be(&body[4..8]) as usize;
    let mut out = Vec::with_capacity(count.min(2_000_000));
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 8 > body.len() {
            break;
        }
        let sample_count = read_u32_be(&body[pos..pos + 4]);
        let delta = read_u32_be(&body[pos + 4..pos + 8]);
        out.push((sample_count, delta));
        pos += 8;
    }
    out
}

fn parse_stss(body: &[u8]) -> std::collections::HashSet<usize> {
    let mut set = std::collections::HashSet::new();
    if body.len() < 8 {
        return set;
    }
    let count = read_u32_be(&body[4..8]) as usize;
    let mut pos = 8usize;
    for _ in 0..count {
        if pos + 4 > body.len() {
            break;
        }
        set.insert(read_u32_be(&body[pos..pos + 4]) as usize);
        pos += 4;
    }
    set
}

fn find_top_level_box<'a>(data: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    find_child_box(data, target)
}

fn find_child_box<'a>(data: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    iter_boxes(data)
        .find(|(t, _)| t == target)
        .map(|(_, body)| body)
}

fn iter_boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut pos = 0usize;
    std::iter::from_fn(move || {
        if pos + 8 > data.len() {
            return None;
        }
        let size32 = read_u32_be(&data[pos..pos + 4]) as u64;
        let box_type: [u8; 4] = data[pos + 4..pos + 8].try_into().ok()?;
        let (box_size, hdr_len) = if size32 == 1 {
            if pos + 16 > data.len() {
                return None;
            }
            (read_u64_be(&data[pos + 8..pos + 16]), 16usize)
        } else if size32 == 0 {
            ((data.len() - pos) as u64, 8usize)
        } else {
            (size32, 8usize)
        };
        let total = usize::try_from(box_size).ok()?;
        if total < hdr_len {
            return None;
        }
        let end = pos.checked_add(total)?;
        if end > data.len() {
            // Allow partial trailing box (e.g. mdat in Range prefix) to stop cleanly
            return None;
        }
        let body = &data[pos + hdr_len..end];
        pos = end;
        Some((box_type, body))
    })
}

#[inline]
fn read_u16_be(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

#[inline]
fn read_u32_be(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_u64_be(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use baka_dovi_core::{DoviPipeline, OutputTarget};
    use std::path::Path;

    #[test]
    fn rejects_non_mp4_payload() {
        let err = DoviTrack::parse(b"not an mp4 file").unwrap_err();
        assert!(matches!(
            err,
            ContainerError::MissingMoov
                | ContainerError::MissingVideoTrack
                | ContainerError::InvalidBox(_)
        ));
    }

    #[test]
    fn validates_local_qq_music_profile5_sample_when_present() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let sample_path = manifest_dir.join("../../.local/qq_dolby_mv_head4m.mp4");
        if !sample_path.exists() {
            return;
        }
        let bytes = std::fs::read(&sample_path).expect("read local sample");
        let track = DoviTrack::parse(&bytes).expect("parse MP4 Dolby Vision track");
        assert_eq!(track.sample_entry_fourcc, "dvh1");
        assert_eq!((track.width, track.height), (1920, 1080));
        assert_eq!(track.nal_length_size, 4);

        let cfg = track.dovi_config.expect("dvcC present");
        assert_eq!(cfg.dv_profile, 5);
        assert_eq!(cfg.dv_level, 4);
        assert_eq!(cfg.codec_string(&track.sample_entry_fourcc), "dvh1.05.04");
        assert!(cfg.bl_present_flag && !cfg.el_present_flag && cfg.rpu_present_flag);

        let resident = track.resident_sample_count(&bytes);
        assert!(
            resident >= 90,
            "expected >= 90 resident samples, got {resident}"
        );

        let mut pipeline = DoviPipeline::new();
        let mut verified = 0usize;
        for sample in track.samples.iter().take(resident) {
            for raw_rpu in track.extract_sample_rpus(&bytes, sample) {
                let rpu = pipeline.push_rpu_nalu(raw_rpu).expect("parse resident RPU");
                assert_eq!(rpu.dovi_profile, 5);
                assert!(rpu.crc32_verified);
                verified += 1;
            }
        }
        assert_eq!(verified, resident);
        let uniforms = pipeline
            .build_gpu_uniforms(OutputTarget::SdrBt709 { peak_nits: 203.0 })
            .expect("GPU uniforms");
        assert_eq!(uniforms.to_le_bytes().len(), 3488);
    }
}
