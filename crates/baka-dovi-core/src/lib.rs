//! Pure-Rust Dolby Vision RPU parser, Profile 5/8 reshaping engine, ITU-R BT.2390
//! dynamic tone mapper, and `wgpu`/WGSL GPU rendering pipeline.
//!
//! Zero third-party dependencies, zero C FFI, `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod bitreader;
pub mod color;
pub mod config;
pub mod crc32;
pub mod gpu;
pub mod nalu;
pub mod reshape;
pub mod rpu;

use std::fmt;

pub use color::{
    ColorParams, DOVI_HPE_LMS_TO_BT2020, OutputTarget, bt2390_eetf_pq, linear_to_srgb, nits_to_pq,
    pq_eotf, pq_oetf, pq12_to_nits,
};
pub use config::DoviConfigRecord;
pub use gpu::{DOVI_RENDER_WGSL, DOVI_UNIFORM_BYTES, DOVI_UNIFORM_FLOATS, DoviGpuUniforms};
pub use nalu::{
    HEVC_NAL_UNSPEC62, HEVC_NAL_UNSPEC63, extract_rpu_nalus_from_annexb,
    extract_rpu_nalus_from_hvcc_sample,
};
pub use reshape::Reshaper;
pub use rpu::{
    ComponentMapping, DmExtBlock, DoviRpu, ExtLevel1, ExtLevel2, ExtLevel4, ExtLevel5, ExtLevel6,
    ExtLevel9, ExtLevel11, ExtLevel254, MappingCurve, RpuDataHeader, RpuDataMapping, RpuDataNlq,
    VdrDmData,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DoviError {
    UnexpectedEof,
    InvalidSyntax(String),
    Unsupported(String),
    CrcMismatch { expected: u32, computed: u32 },
}

impl fmt::Display for DoviError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of Dolby Vision bitstream"),
            Self::InvalidSyntax(msg) => write!(f, "invalid Dolby Vision syntax: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported Dolby Vision feature: {msg}"),
            Self::CrcMismatch { expected, computed } => write!(
                f,
                "Dolby Vision RPU CRC-32 mismatch (expected 0x{expected:08x}, computed 0x{computed:08x})"
            ),
        }
    }
}

impl std::error::Error for DoviError {}

pub type Result<T> = std::result::Result<T, DoviError>;

/// Stateful Dolby Vision frame processor supporting `use_prev_vdr_rpu_flag` caching,
/// reusable RBSP scratch buffers, automatic deduplication of unchanged reshaping curves,
/// and cached precomputed `OutputTarget` constants.
#[derive(Debug, Default, Clone)]
pub struct DoviPipeline {
    last_reshaper: Option<Reshaper>,
    last_color: Option<ColorParams>,
    rbsp_scratch: Vec<u8>,
    cached_target: Option<(OutputTarget, f32, f32, f64)>,
    cached_uniforms: Option<DoviGpuUniforms>,
    uniforms_dirty: bool,
}

impl DoviPipeline {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear cached RPU history (call on seek or stream switch).
    pub fn reset(&mut self) {
        self.last_reshaper = None;
        self.last_color = None;
        self.rbsp_scratch.clear();
        self.cached_uniforms = None;
        self.uniforms_dirty = true;
    }

    /// Ingest a raw `NAL_UNSPEC62` Dolby Vision RPU packet, returning full parsed metadata.
    pub fn push_rpu_nalu(&mut self, raw: &[u8]) -> Result<DoviRpu> {
        let rpu = DoviRpu::parse_unspec62_nalu_with_scratch(raw, &mut self.rbsp_scratch)?;
        if let Some(mapping) = rpu.mapping {
            if let Some(ref mut reshaper) = self.last_reshaper {
                if reshaper.update_mapping(mapping) {
                    self.uniforms_dirty = true;
                }
            } else {
                self.last_reshaper = Some(Reshaper::from_mapping(mapping));
                self.uniforms_dirty = true;
            }
        }
        if let Some(ref dm) = rpu.dm_data {
            let color = ColorParams::from_dm(dm);
            if self.last_color.as_ref() != Some(&color) {
                self.last_color = Some(color);
                self.uniforms_dirty = true;
            }
        }
        Ok(rpu)
    }

    /// Zero-heap-allocation real-time playback hot path: verifies MPEG-2 CRC-32 and updates
    /// active reshaper + color parameters directly without allocating extension-block vectors.
    /// Returns the verified 32-bit CRC.
    pub fn ingest_rpu_nalu_fast(&mut self, raw: &[u8]) -> Result<u32> {
        let (header, mapping, color, crc) = rpu::parse_unspec62_fast(raw, &mut self.rbsp_scratch)?;
        let _ = header;
        if let Some(mapping) = mapping {
            if let Some(ref mut reshaper) = self.last_reshaper {
                if reshaper.update_mapping(mapping) {
                    self.uniforms_dirty = true;
                }
            } else {
                self.last_reshaper = Some(Reshaper::from_mapping(mapping));
                self.uniforms_dirty = true;
            }
        }
        if let Some(color) = color
            && self.last_color.as_ref() != Some(&color)
        {
            self.last_color = Some(color);
            self.uniforms_dirty = true;
        }
        Ok(crc)
    }

    /// Return a borrowed reference to the cached GPU uniform payload, rebuilding only when
    /// reshaping curves, DM color metadata, or `OutputTarget` actually changed.
    pub fn gpu_uniforms_ref(&mut self, target: OutputTarget) -> Option<&DoviGpuUniforms> {
        let target_changed = self
            .cached_target
            .map(|(t, _, _, _)| t != target)
            .unwrap_or(true);
        if target_changed {
            let (mode_id, peak_nits) = match target {
                OutputTarget::SdrBt709 { peak_nits } => (0.0f32, peak_nits),
                OutputTarget::Hdr10Bt2020 { peak_nits } => (1.0f32, peak_nits),
                OutputTarget::LinearBt2020 => (2.0f32, 10_000.0),
            };
            let dst_max_pq = nits_to_pq(peak_nits) as f32;
            let sdr_scale = 10_000.0 / peak_nits.max(80.0);
            self.cached_target = Some((target, mode_id, dst_max_pq, sdr_scale));
            self.uniforms_dirty = true;
        }
        if self.uniforms_dirty || self.cached_uniforms.is_none() {
            let reshaper = self.last_reshaper.as_ref()?;
            let color = self.last_color.as_ref()?;
            let (_, mode_id, dst_max_pq, sdr_scale) = self.cached_target?;
            self.cached_uniforms = Some(DoviGpuUniforms::build_precomputed(
                reshaper, color, mode_id, dst_max_pq, sdr_scale,
            ));
            self.uniforms_dirty = false;
        }
        self.cached_uniforms.as_ref()
    }

    /// Build GPU uniform payload for the currently active frame.
    pub fn build_gpu_uniforms(&self, target: OutputTarget) -> Option<DoviGpuUniforms> {
        let reshaper = self.last_reshaper.as_ref()?;
        let color = self.last_color.as_ref()?;
        Some(DoviGpuUniforms::build(reshaper, color, target))
    }

    /// Evaluate a single normalized 10-bit pixel `[Y, Cb, Cr]` in `[0.0, 1.0]` on CPU.
    pub fn render_pixel(&self, ycbcr: [f64; 3], target: OutputTarget) -> Option<[f64; 3]> {
        let reshaper = self.last_reshaper.as_ref()?;
        let color = self.last_color.as_ref()?;
        let reshaped = reshaper.reshape_pixel(ycbcr);
        Some(color.render_pixel(reshaped, target))
    }

    pub fn active_reshaper(&self) -> Option<&Reshaper> {
        self.last_reshaper.as_ref()
    }

    pub fn active_color(&self) -> Option<&ColorParams> {
        self.last_color.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real Dolby Vision Profile 5 (`dvh1.05.04`, CM v4.0) RPU frame #0 vector.
    const PROFILE5_RPU_HEX: &str = concat!(
        "7c01190809004061b6506e20000401f150a6401002bc26801ffc00fffa80139c",
        "3021dee035c2f420a8183eb535d30c6a33218a82b0454720960af7903aa12578",
        "3f7b0fdbdb966a87746ee9137479093faa2aeb1b70af29f0ed6ca8e59edd2c18",
        "97dc39428981d71058e8a48269f6b8cfa5766a64d7cd9f1cf1d4c9d317440000",
        "63e0d224001f8b6088640000217d4ae000000300010000030001000003000857",
        "3fd47fd47fd468573fd47fd47fd468573fffe0000003000003000003000c8401",
        "f01c2a1030080057e26680c028216bd7ee6178008004000180564702f000f570",
        "010008000300b01e006001ffa002001000080881a40a20140000030000030000",
        "030048301f40000811f81109c0301c0040030a80b08018008008008008008004",
        "120460a189f300000303050ccf9800013fe0002024df31a480"
    );

    fn decode_hex(s: &str) -> Vec<u8> {
        s.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let hi = (pair[0] as char).to_digit(16).unwrap() as u8;
                let lo = (pair[1] as char).to_digit(16).unwrap() as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    #[test]
    fn parses_profile5_cmv4_rpu_and_verifies_neutral_grey_color() {
        let raw = decode_hex(PROFILE5_RPU_HEX);
        let mut pipeline = DoviPipeline::new();
        let rpu = pipeline.push_rpu_nalu(&raw).expect("valid Profile 5 RPU");

        assert_eq!(rpu.dovi_profile, 5);
        assert!(rpu.crc32_verified);
        assert_eq!(rpu.crc32, 0x24df_31a4);
        assert_eq!(rpu.header.bl_bit_depth(), 10);
        assert_eq!(rpu.header.vdr_bit_depth(), 12);
        assert!(rpu.header.bl_video_full_range_flag);

        let mapping = rpu.mapping.as_ref().expect("mapping present");
        assert_eq!(mapping.components[0].curves().len(), 8);
        assert_eq!(mapping.components[1].curves().len(), 1);
        assert_eq!(mapping.components[2].curves().len(), 1);

        let dm = rpu.dm_data.as_ref().expect("DM present");
        assert_eq!(dm.signal_color_space, 2);
        assert_eq!(dm.signal_eotf, 65535);
        assert_eq!(dm.ext_blocks.len(), 13);
        let l1 = dm.level1().expect("Level 1 present");
        assert_eq!((l1.min_pq, l1.avg_pq, l1.max_pq), (0, 1229, 2812));
        let l6 = dm.level6().expect("Level 6 present");
        assert_eq!(l6.max_display_mastering_luminance, 1000);
        assert_eq!(l6.max_content_light_level, 575);
        let l254 = dm.level254().expect("CM v4.0 Level 254 present");
        assert_eq!((l254.dm_mode, l254.dm_version_index), (0, 2));

        // Verify IPTPQc2 neutral grey: when reshaped (I, P, T) = (0.5, 0.5, 0.5),
        // linear BT.2020 and SDR BT.709 outputs MUST be neutral achromatic grey (R == G == B).
        let color = pipeline.active_color().unwrap();
        let lin_grey = color.render_pixel([0.5, 0.5, 0.5], OutputTarget::LinearBt2020);
        assert!(
            (lin_grey[0] - lin_grey[1]).abs() < 1e-4,
            "lin_grey={lin_grey:?}"
        );
        assert!(
            (lin_grey[1] - lin_grey[2]).abs() < 1e-4,
            "lin_grey={lin_grey:?}"
        );

        let sdr_grey =
            color.render_pixel([0.5, 0.5, 0.5], OutputTarget::SdrBt709 { peak_nits: 203.0 });
        assert!(
            sdr_grey[0] > 0.4 && sdr_grey[0] < 0.9,
            "sdr_grey={sdr_grey:?}"
        );
        assert!(
            (sdr_grey[0] - sdr_grey[1]).abs() < 1e-3,
            "sdr_grey={sdr_grey:?}"
        );
        assert!(
            (sdr_grey[1] - sdr_grey[2]).abs() < 1e-3,
            "sdr_grey={sdr_grey:?}"
        );

        // Verify BL-space neutral chroma inverse points (where reshaped P == 0.5, T == 0.5)
        let bl_neutral = [
            0.5,
            (0.5 + 0.088_42) / 1.393_92,
            (0.5 + 0.110_87) / 1.394_19,
        ];
        let sdr_bl = pipeline
            .render_pixel(bl_neutral, OutputTarget::SdrBt709 { peak_nits: 203.0 })
            .unwrap();
        assert!((sdr_bl[0] - sdr_bl[1]).abs() < 2e-3, "sdr_bl={sdr_bl:?}");
        assert!((sdr_bl[1] - sdr_bl[2]).abs() < 2e-3, "sdr_bl={sdr_bl:?}");

        // Verify GPU uniform payload size & byte alignment (std140: 218 vec4 = 872 floats = 3488 bytes)
        let uniforms = pipeline
            .build_gpu_uniforms(OutputTarget::SdrBt709 { peak_nits: 203.0 })
            .unwrap();
        assert_eq!(uniforms.floats.len(), 872);
        assert_eq!(uniforms.to_le_bytes().len(), 3488);
    }

    #[test]
    fn rejects_corrupted_rpu_crc32() {
        let mut raw = decode_hex(PROFILE5_RPU_HEX);
        raw[40] ^= 0x01;
        let err = DoviRpu::parse_unspec62_nalu(&raw).unwrap_err();
        assert!(matches!(err, DoviError::CrcMismatch { .. }), "got {err:?}");
    }
}
