//! Top-level Dolby Vision RPU parser (`DoviRpu::parse_unspec62_nalu`).

pub mod dm;
pub mod header;
pub mod mapping;
pub mod nlq;

use crate::{
    DoviError, Result,
    bitreader::{BitReader, unescape_rbsp_into},
    crc32::crc32_mpeg2,
};
pub use dm::{
    DmExtBlock, ExtLevel1, ExtLevel2, ExtLevel4, ExtLevel5, ExtLevel6, ExtLevel9, ExtLevel11,
    ExtLevel254, VdrDmData,
};
pub use header::RpuDataHeader;
pub use mapping::{ComponentMapping, MappingCurve, RpuDataMapping};
pub use nlq::{ComponentNlq, RpuDataNlq};

/// Leading byte identifying a Dolby Vision RPU inside HEVC `NAL_UNSPEC62`.
pub const RPU_NAL_PREFIX: u8 = 0x19;

/// Parsed, CRC-32 verified Dolby Vision Reference Processing Unit (RPU).
#[derive(Debug, Clone, PartialEq)]
pub struct DoviRpu {
    pub header: RpuDataHeader,
    pub mapping: Option<RpuDataMapping>,
    pub nlq: Option<RpuDataNlq>,
    pub dm_data: Option<VdrDmData>,
    pub crc32: u32,
    pub crc32_verified: bool,
    pub dovi_profile: u8,
}

impl DoviRpu {
    /// Parse a Dolby Vision RPU from an HEVC `NAL_UNSPEC62` payload.
    ///
    /// Accepts either:
    /// - Payload starting directly with `0x19` (after the 2-byte `0x7c 0x01` HEVC header), OR
    /// - Full NAL including leading `0x7c 0x01 0x19`, OR
    /// - Annex-B prefixed (`00 00 01 7c 01 19` / `00 00 00 01 7c 01 19`).
    pub fn parse_unspec62_nalu(raw: &[u8]) -> Result<Self> {
        let mut scratch = Vec::with_capacity(raw.len());
        Self::parse_unspec62_nalu_with_scratch(raw, &mut scratch)
    }

    /// Parse a Dolby Vision RPU reusing a caller-provided RBSP scratch buffer (zero RBSP heap allocation).
    pub fn parse_unspec62_nalu_with_scratch(raw: &[u8], rbsp: &mut Vec<u8>) -> Result<Self> {
        let trimmed = strip_hevc_prefix(raw)?;
        unescape_rbsp_into(trimmed, rbsp);
        if rbsp.len() < 7 {
            return Err(DoviError::UnexpectedEof);
        }
        if rbsp[0] != RPU_NAL_PREFIX {
            return Err(DoviError::InvalidSyntax(format!(
                "expected RPU prefix 0x19, got 0x{:02x}",
                rbsp[0]
            )));
        }

        // Strip trailing zero padding and locate trailing RBSP stop byte (0x80)
        let mut end = rbsp.len();
        while end > 1 && rbsp[end - 1] == 0x00 {
            end -= 1;
        }
        if end < 6 || rbsp[end - 1] != 0x80 {
            return Err(DoviError::InvalidSyntax(
                "missing trailing 0x80 RBSP stop byte in RPU".into(),
            ));
        }
        let crc_end = end - 1;
        let crc_start = crc_end - 4;
        let expected_crc = u32::from_be_bytes([
            rbsp[crc_start],
            rbsp[crc_start + 1],
            rbsp[crc_start + 2],
            rbsp[crc_start + 3],
        ]);
        let body = &rbsp[1..crc_start];
        let computed_crc = crc32_mpeg2(body);
        let crc32_verified = computed_crc == expected_crc;
        if !crc32_verified {
            return Err(DoviError::CrcMismatch {
                expected: expected_crc,
                computed: computed_crc,
            });
        }

        let mut reader = BitReader::new(body);
        let header = RpuDataHeader::parse(&mut reader)?;

        let (mapping, nlq) = if header.use_prev_vdr_rpu_flag {
            (None, None)
        } else {
            let map = RpuDataMapping::parse(&mut reader, &header)?;
            let nlq = if !header.disable_residual_flag {
                let method = map.nlq_method_idc.unwrap_or(0);
                Some(RpuDataNlq::parse(&mut reader, &header, method)?)
            } else {
                None
            };
            (Some(map), nlq)
        };

        let dm_data = if header.vdr_dm_metadata_present_flag {
            Some(VdrDmData::parse(&mut reader, body.len() * 8)?)
        } else {
            None
        };

        let dovi_profile = header.inferred_profile(dm_data.as_ref().map(|d| d.signal_color_space));

        Ok(Self {
            header,
            mapping,
            nlq,
            dm_data,
            crc32: expected_crc,
            crc32_verified,
            dovi_profile,
        })
    }
}

/// Zero-heap-allocation hot-path RPU parser used by [`crate::DoviPipeline::ingest_rpu_nalu_fast`].
pub(crate) fn parse_unspec62_fast(
    raw: &[u8],
    rbsp: &mut Vec<u8>,
) -> Result<(
    RpuDataHeader,
    Option<RpuDataMapping>,
    Option<crate::ColorParams>,
    u32,
)> {
    let trimmed = strip_hevc_prefix(raw)?;
    unescape_rbsp_into(trimmed, rbsp);
    if rbsp.len() < 7 {
        return Err(DoviError::UnexpectedEof);
    }
    if rbsp[0] != RPU_NAL_PREFIX {
        return Err(DoviError::InvalidSyntax(format!(
            "expected RPU prefix 0x19, got 0x{:02x}",
            rbsp[0]
        )));
    }
    let mut end = rbsp.len();
    while end > 1 && rbsp[end - 1] == 0x00 {
        end -= 1;
    }
    if end < 6 || rbsp[end - 1] != 0x80 {
        return Err(DoviError::InvalidSyntax(
            "missing trailing 0x80 RBSP stop byte in RPU".into(),
        ));
    }
    let crc_end = end - 1;
    let crc_start = crc_end - 4;
    let expected_crc = u32::from_be_bytes([
        rbsp[crc_start],
        rbsp[crc_start + 1],
        rbsp[crc_start + 2],
        rbsp[crc_start + 3],
    ]);
    let body = &rbsp[1..crc_start];
    let computed_crc = crc32_mpeg2(body);
    if computed_crc != expected_crc {
        return Err(DoviError::CrcMismatch {
            expected: expected_crc,
            computed: computed_crc,
        });
    }

    let mut reader = BitReader::new(body);
    let header = RpuDataHeader::parse(&mut reader)?;
    let mapping = if header.use_prev_vdr_rpu_flag {
        None
    } else {
        let map = RpuDataMapping::parse(&mut reader, &header)?;
        if !header.disable_residual_flag {
            let method = map.nlq_method_idc.unwrap_or(0);
            let _ = RpuDataNlq::parse(&mut reader, &header, method)?;
        }
        Some(map)
    };
    let color = if header.vdr_dm_metadata_present_flag {
        Some(VdrDmData::parse_color_params_only(
            &mut reader,
            body.len() * 8,
        )?)
    } else {
        None
    };

    Ok((header, mapping, color, expected_crc))
}

fn strip_hevc_prefix(raw: &[u8]) -> Result<&[u8]> {
    let mut s = raw;
    if s.starts_with(&[0x00, 0x00, 0x00, 0x01]) {
        s = &s[4..];
    } else if s.starts_with(&[0x00, 0x00, 0x01]) {
        s = &s[3..];
    }
    if s.len() >= 3 && ((s[0] >> 1) & 0x3f) == 62 {
        s = &s[2..];
    }
    if s.is_empty() {
        return Err(DoviError::UnexpectedEof);
    }
    Ok(s)
}
