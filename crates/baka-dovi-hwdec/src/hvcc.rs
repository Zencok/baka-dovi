//! ISO/IEC 14496-15 `hvcC` configuration parser & HVCC -> Annex-B bitstream converter.
//!
//! Used across Windows Media Foundation, macOS VideoToolbox, and Linux VA-API/GStreamer
//! backends to extract VPS/SPS/PPS parameter sets and strip Dolby Vision `NAL_UNSPEC62`
//! RPU units before feeding strict OS HEVC decoders.

#![forbid(unsafe_code)]

use crate::{HwdecError, Result};
use baka_dovi_core::{HEVC_NAL_UNSPEC62, HEVC_NAL_UNSPEC63};

/// Extracted raw HEVC parameter set NAL units (without start codes).
#[derive(Debug, Clone, Default)]
pub struct HevcParameterSets {
    pub vps: Vec<Vec<u8>>,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
    pub nal_length_size: u8,
}

impl HevcParameterSets {
    /// Parse an ISO/IEC 14496-15 `hvcC` (`HEVCDecoderConfigurationRecord`) payload.
    pub fn parse_hvcc(hvcc: &[u8]) -> Result<Self> {
        if hvcc.len() < 23 {
            return Err(HwdecError::InvalidHvcc(
                "hvcC box shorter than 23 bytes".into(),
            ));
        }
        let nal_length_size = (hvcc[21] & 0x03) + 1;
        let num_arrays = hvcc[22] as usize;

        let mut out = Self {
            nal_length_size,
            ..Default::default()
        };

        let mut pos = 23usize;
        for _ in 0..num_arrays {
            if pos + 3 > hvcc.len() {
                return Err(HwdecError::InvalidHvcc(
                    "truncated hvcC NAL array header".into(),
                ));
            }
            let nal_type = hvcc[pos] & 0x3f;
            let num_nalus = u16::from_be_bytes([hvcc[pos + 1], hvcc[pos + 2]]) as usize;
            pos += 3;

            for _ in 0..num_nalus {
                if pos + 2 > hvcc.len() {
                    return Err(HwdecError::InvalidHvcc("truncated hvcC NAL length".into()));
                }
                let len = u16::from_be_bytes([hvcc[pos], hvcc[pos + 1]]) as usize;
                pos += 2;
                if pos + len > hvcc.len() {
                    return Err(HwdecError::InvalidHvcc("truncated hvcC NAL payload".into()));
                }
                let nalu = hvcc[pos..pos + len].to_vec();
                pos += len;

                match nal_type {
                    32 => out.vps.push(nalu),
                    33 => out.sps.push(nalu),
                    34 => out.pps.push(nalu),
                    _ => {}
                }
            }
        }

        if out.sps.is_empty() || out.pps.is_empty() {
            return Err(HwdecError::InvalidHvcc(
                "hvcC missing mandatory SPS/PPS parameter sets".into(),
            ));
        }

        Ok(out)
    }

    /// Encode VPS + SPS + PPS as an Annex-B byte stream (`00 00 00 01 <nalu>`).
    pub fn to_annexb(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for nalu in self.vps.iter().chain(&self.sps).chain(&self.pps) {
            out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
            out.extend_from_slice(nalu);
        }
        out
    }

    /// Flatten all parameter sets in VPS -> SPS -> PPS order (for macOS VideoToolbox).
    pub fn all_slices(&self) -> Vec<&[u8]> {
        self.vps
            .iter()
            .chain(&self.sps)
            .chain(&self.pps)
            .map(Vec::as_slice)
            .collect()
    }
}

/// Append a length-prefixed HVCC access unit as Annex-B (`00 00 00 01 <nalu>`) into `out`.
pub fn hvcc_sample_to_annexb_into(
    sample: &[u8],
    nal_length_size: u8,
    strip_dovi_rpu: bool,
    out: &mut Vec<u8>,
) {
    let len_size = usize::from(nal_length_size.clamp(1, 4));
    out.reserve(sample.len() + 32);
    let mut pos = 0usize;

    while pos + len_size <= sample.len() {
        let mut nal_len = 0usize;
        for b in &sample[pos..pos + len_size] {
            nal_len = (nal_len << 8) | usize::from(*b);
        }
        pos += len_size;
        if nal_len == 0 || pos + nal_len > sample.len() {
            break;
        }
        let nalu = &sample[pos..pos + nal_len];
        pos += nal_len;

        let nal_type = (nalu[0] >> 1) & 0x3f;
        if strip_dovi_rpu && (nal_type == HEVC_NAL_UNSPEC62 || nal_type == HEVC_NAL_UNSPEC63) {
            continue;
        }
        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        out.extend_from_slice(nalu);
    }
}

/// Convert a length-prefixed HVCC access unit into Annex-B (`00 00 00 01 <nalu>`).
///
/// When `strip_dovi_rpu` is `true`, strips Dolby Vision `NAL_UNSPEC62` (RPU) and
/// `NAL_UNSPEC63` (EL) units so strict OS HEVC decoders never reject them.
pub fn hvcc_sample_to_annexb(sample: &[u8], nal_length_size: u8, strip_dovi_rpu: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 32);
    hvcc_sample_to_annexb_into(sample, nal_length_size, strip_dovi_rpu, &mut out);
    out
}

/// Filter Dolby Vision `NAL_UNSPEC62`/`NAL_UNSPEC63` units out of an HVCC length-prefixed
/// sample while keeping 4-byte length prefixes (used by macOS VideoToolbox `CMSampleBuffer`).
pub fn strip_dovi_from_hvcc_sample(sample: &[u8], nal_length_size: u8) -> Vec<u8> {
    let len_size = usize::from(nal_length_size.clamp(1, 4));
    let mut out = Vec::with_capacity(sample.len());
    let mut pos = 0usize;

    while pos + len_size <= sample.len() {
        let mut nal_len = 0usize;
        for b in &sample[pos..pos + len_size] {
            nal_len = (nal_len << 8) | usize::from(*b);
        }
        pos += len_size;
        if nal_len == 0 || pos + nal_len > sample.len() {
            break;
        }
        let nalu = &sample[pos..pos + nal_len];
        pos += nal_len;

        let nal_type = (nalu[0] >> 1) & 0x3f;
        if nal_type == HEVC_NAL_UNSPEC62 || nal_type == HEVC_NAL_UNSPEC63 {
            continue;
        }
        out.extend_from_slice(&(nalu.len() as u32).to_be_bytes());
        out.extend_from_slice(nalu);
    }
    out
}
