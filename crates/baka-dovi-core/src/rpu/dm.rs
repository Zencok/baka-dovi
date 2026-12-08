//! Dolby Vision Display Management metadata (`vdr_dm_data`), including
//! color conversion matrices and DM v1 / v2.x extension blocks (L1, L2, L5, L6, L8, L9, L11).

use crate::{Result, bitreader::BitReader, color::ColorParams};

/// Level 1 dynamic scene luminance metadata (12-bit PQ codes in `[0, 4095]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel1 {
    pub min_pq: u16,
    pub max_pq: u16,
    pub avg_pq: u16,
}

/// Level 2 creative trim pass for a specific target display peak luminance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel2 {
    pub target_max_pq: u16,
    pub trim_slope: u16,
    pub trim_offset: u16,
    pub trim_power: u16,
    pub trim_chroma_weight: u16,
    pub trim_saturation_gain: u16,
    pub ms_weight: i16,
}

/// Level 4 dynamic anchor metadata (brightness stabilization).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel4 {
    pub anchor_pq: u16,
    pub anchor_power: u16,
}

/// Level 5 active area letterbox / pillarbox pixel offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel5 {
    pub active_area_left_offset: u16,
    pub active_area_right_offset: u16,
    pub active_area_top_offset: u16,
    pub active_area_bottom_offset: u16,
}

/// Level 6 static HDR10 mastering display and content light level metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel6 {
    pub max_display_mastering_luminance: u16,
    pub min_display_mastering_luminance: u16,
    pub max_content_light_level: u16,
    pub max_frame_average_light_level: u16,
}

/// Level 9 mastering display color primaries (`source_primary_index`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel9 {
    pub source_primary_index: u8,
}

/// Level 11 content type & whitepoint metadata (CMv4.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel11 {
    pub content_type: u8,
    pub whitepoint: u8,
    pub reference_mode_flag: bool,
}

/// Level 254 Dolby Vision Content Mapping version marker (CM v4.0 / DM v2.x).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtLevel254 {
    pub dm_mode: u8,
    pub dm_version_index: u8,
}

/// Parsed Display Management extension block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DmExtBlock {
    Level1(ExtLevel1),
    Level2(ExtLevel2),
    Level4(ExtLevel4),
    Level5(ExtLevel5),
    Level6(ExtLevel6),
    Level9(ExtLevel9),
    Level11(ExtLevel11),
    Level254(ExtLevel254),
    Other { level: u8, length_bytes: usize },
}

/// Complete `vdr_dm_data` payload.
#[derive(Debug, Clone, PartialEq)]
pub struct VdrDmData {
    pub affected_dm_metadata_id: u64,
    pub current_dm_metadata_id: u64,
    pub scene_refresh_flag: u64,
    /// Raw Q2.13 fixed-point 3x3 matrix (`YCbCr/IPTPQc2 -> RGB/LMS`).
    pub ycc_to_rgb_coef: [i16; 9],
    /// Raw Q4.28 fixed-point 3-vector offset.
    pub ycc_to_rgb_offset: [u32; 3],
    /// Raw Q2.14 fixed-point 3x3 matrix (`RGB -> LMS`).
    pub rgb_to_lms_coef: [i16; 9],
    pub signal_eotf: u16,
    pub signal_eotf_param0: u16,
    pub signal_eotf_param1: u16,
    pub signal_eotf_param2: u32,
    pub signal_bit_depth: u8,
    /// `0` = YCbCr, `1` = RGB, `2` = IPT (Profile 5 IPTPQc2).
    pub signal_color_space: u8,
    pub signal_chroma_format: u8,
    pub signal_full_range_flag: u8,
    pub source_min_pq: u16,
    pub source_max_pq: u16,
    pub source_diagonal: u16,
    pub ext_blocks: Vec<DmExtBlock>,
}

impl VdrDmData {
    /// Floating-point 3x3 `ycc_to_rgb` matrix (`coef / 8192.0`).
    pub fn ycc_to_rgb_matrix(&self) -> [[f64; 3]; 3] {
        let c = self.ycc_to_rgb_coef;
        let s = 1.0 / 8192.0;
        [
            [c[0] as f64 * s, c[1] as f64 * s, c[2] as f64 * s],
            [c[3] as f64 * s, c[4] as f64 * s, c[5] as f64 * s],
            [c[6] as f64 * s, c[7] as f64 * s, c[8] as f64 * s],
        ]
    }

    /// Floating-point 3-vector `ycc_to_rgb` offset (`offset / 2^28`).
    pub fn ycc_to_rgb_offset_f64(&self) -> [f64; 3] {
        let s = 1.0 / 268_435_456.0;
        [
            self.ycc_to_rgb_offset[0] as f64 * s,
            self.ycc_to_rgb_offset[1] as f64 * s,
            self.ycc_to_rgb_offset[2] as f64 * s,
        ]
    }

    /// Floating-point 3x3 `rgb_to_lms` matrix (`coef / 16384.0`).
    pub fn rgb_to_lms_matrix(&self) -> [[f64; 3]; 3] {
        let c = self.rgb_to_lms_coef;
        let s = 1.0 / 16384.0;
        [
            [c[0] as f64 * s, c[1] as f64 * s, c[2] as f64 * s],
            [c[3] as f64 * s, c[4] as f64 * s, c[5] as f64 * s],
            [c[6] as f64 * s, c[7] as f64 * s, c[8] as f64 * s],
        ]
    }

    /// First Level 1 dynamic scene brightness block if present.
    pub fn level1(&self) -> Option<ExtLevel1> {
        self.ext_blocks.iter().find_map(|b| match b {
            DmExtBlock::Level1(l1) => Some(*l1),
            _ => None,
        })
    }

    /// First Level 5 active area crop block if present.
    pub fn level5(&self) -> Option<ExtLevel5> {
        self.ext_blocks.iter().find_map(|b| match b {
            DmExtBlock::Level5(l5) => Some(*l5),
            _ => None,
        })
    }

    /// First Level 6 static HDR10 mastering light level block if present.
    pub fn level6(&self) -> Option<ExtLevel6> {
        self.ext_blocks.iter().find_map(|b| match b {
            DmExtBlock::Level6(l6) => Some(*l6),
            _ => None,
        })
    }

    /// Level 254 CM version marker if present (DM v2.x / CM v4.0).
    pub fn level254(&self) -> Option<ExtLevel254> {
        self.ext_blocks.iter().find_map(|b| match b {
            DmExtBlock::Level254(l254) => Some(*l254),
            _ => None,
        })
    }

    /// Zero-allocation fast-path DM parser for real-time playback: extracts color matrices
    /// and Level 1 scene brightness directly into [`ColorParams`] without allocating a `Vec`.
    pub fn parse_color_params_only(
        r: &mut BitReader<'_>,
        payload_bit_limit: usize,
    ) -> Result<ColorParams> {
        let _affected = r.read_ue()?;
        let _current = r.read_ue()?;
        let _scene_refresh = r.read_ue()?;

        let mut ycc_to_rgb_coef = [0i16; 9];
        for slot in &mut ycc_to_rgb_coef {
            *slot = r.read_i64(16)? as i16;
        }
        let mut ycc_to_rgb_offset = [0u32; 3];
        for slot in &mut ycc_to_rgb_offset {
            *slot = r.read_u32(32)?;
        }
        let mut rgb_to_lms_coef = [0i16; 9];
        for slot in &mut rgb_to_lms_coef {
            *slot = r.read_i64(16)? as i16;
        }

        // Skip signal_eotf(16) + param0(16) + param1(16) + param2(32) + signal_bit_depth(5) = 85 bits
        r.skip(85)?;
        let signal_color_space = r.read_u8(2)?;
        // Skip signal_chroma_format(2) + signal_full_range_flag(2) = 4 bits
        r.skip(4)?;
        let source_min_pq = r.read_u16(12)?;
        let source_max_pq = r.read_u16(12)?;
        // Skip source_diagonal(10)
        r.skip(10)?;

        let mut l1: Option<ExtLevel1> = None;
        // Scan DM v1 extension blocks to grab Level 1 (usually ext[0]); stop as soon as found.
        if r.bits_read() < payload_bit_limit {
            let num_ext_blocks = r.read_ue()? as usize;
            if num_ext_blocks > 0 {
                r.align_to_byte()?;
                for _ in 0..num_ext_blocks {
                    if r.bits_read() >= payload_bit_limit {
                        break;
                    }
                    let ext_len_bytes = r.read_ue()? as usize;
                    let level = r.read_u8(8)?;
                    let block_total_bits = ext_len_bytes.saturating_mul(8);
                    if r.bits_read() + block_total_bits > payload_bit_limit {
                        break;
                    }
                    if level == 1 && ext_len_bytes >= 5 {
                        let min_pq = r.read_u16(12)?;
                        let max_pq = r.read_u16(12)?;
                        let avg_pq = r.read_u16(12)?;
                        l1 = Some(ExtLevel1 {
                            min_pq,
                            max_pq,
                            avg_pq,
                        });
                        break;
                    }
                    r.skip(block_total_bits)?;
                }
            }
        }

        let s_ycc = 1.0 / 8192.0;
        let ycc_mat = [
            [
                ycc_to_rgb_coef[0] as f64 * s_ycc,
                ycc_to_rgb_coef[1] as f64 * s_ycc,
                ycc_to_rgb_coef[2] as f64 * s_ycc,
            ],
            [
                ycc_to_rgb_coef[3] as f64 * s_ycc,
                ycc_to_rgb_coef[4] as f64 * s_ycc,
                ycc_to_rgb_coef[5] as f64 * s_ycc,
            ],
            [
                ycc_to_rgb_coef[6] as f64 * s_ycc,
                ycc_to_rgb_coef[7] as f64 * s_ycc,
                ycc_to_rgb_coef[8] as f64 * s_ycc,
            ],
        ];
        let s_off = 1.0 / 268_435_456.0;
        let ycc_off = [
            ycc_to_rgb_offset[0] as f64 * s_off,
            ycc_to_rgb_offset[1] as f64 * s_off,
            ycc_to_rgb_offset[2] as f64 * s_off,
        ];
        let s_lms = 1.0 / 16384.0;
        let r2l_mat = [
            [
                rgb_to_lms_coef[0] as f64 * s_lms,
                rgb_to_lms_coef[1] as f64 * s_lms,
                rgb_to_lms_coef[2] as f64 * s_lms,
            ],
            [
                rgb_to_lms_coef[3] as f64 * s_lms,
                rgb_to_lms_coef[4] as f64 * s_lms,
                rgb_to_lms_coef[5] as f64 * s_lms,
            ],
            [
                rgb_to_lms_coef[6] as f64 * s_lms,
                rgb_to_lms_coef[7] as f64 * s_lms,
                rgb_to_lms_coef[8] as f64 * s_lms,
            ],
        ];
        let (min_pq12, max_pq12, avg_pq12) = if let Some(l) = l1 {
            (l.min_pq, l.max_pq, l.avg_pq)
        } else {
            (source_min_pq, source_max_pq, 2048)
        };

        Ok(ColorParams::from_raw_fields(
            signal_color_space,
            ycc_mat,
            ycc_off,
            r2l_mat,
            min_pq12,
            max_pq12,
            avg_pq12,
        ))
    }

    pub fn parse(r: &mut BitReader<'_>, payload_bit_limit: usize) -> Result<Self> {
        let affected_dm_metadata_id = r.read_ue()?;
        let current_dm_metadata_id = r.read_ue()?;
        let scene_refresh_flag = r.read_ue()?;

        let mut ycc_to_rgb_coef = [0i16; 9];
        for slot in &mut ycc_to_rgb_coef {
            *slot = r.read_i64(16)? as i16;
        }
        let mut ycc_to_rgb_offset = [0u32; 3];
        for slot in &mut ycc_to_rgb_offset {
            *slot = r.read_u32(32)?;
        }
        let mut rgb_to_lms_coef = [0i16; 9];
        for slot in &mut rgb_to_lms_coef {
            *slot = r.read_i64(16)? as i16;
        }

        let signal_eotf = r.read_u16(16)?;
        let signal_eotf_param0 = r.read_u16(16)?;
        let signal_eotf_param1 = r.read_u16(16)?;
        let signal_eotf_param2 = r.read_u32(32)?;
        let signal_bit_depth = r.read_u8(5)?;
        let signal_color_space = r.read_u8(2)?;
        let signal_chroma_format = r.read_u8(2)?;
        let signal_full_range_flag = r.read_u8(2)?;
        let source_min_pq = r.read_u16(12)?;
        let source_max_pq = r.read_u16(12)?;
        let source_diagonal = r.read_u16(10)?;

        let mut ext_blocks = Vec::with_capacity(16);

        // Parse DM v1 extension blocks (and optional CMv4.0 DM v2.x group if present before CRC)
        for group in 0..2 {
            let rem_bits = payload_bit_limit.saturating_sub(r.bits_read());
            if group == 0 && rem_bits == 0 {
                break;
            }
            if group == 1 && rem_bits < 8 {
                break;
            }
            let num_ext_blocks = r.read_ue()? as usize;
            if num_ext_blocks == 0 {
                // Check if byte-aligned CMv4.0 extension group follows
                if !r.is_byte_aligned() {
                    let rem = 8 - (r.bits_read() & 7);
                    if r.bits_read() + rem <= payload_bit_limit {
                        r.skip(rem)?;
                    }
                }
                continue;
            }
            r.align_to_byte()?;
            for _ in 0..num_ext_blocks {
                if r.bits_read() >= payload_bit_limit {
                    break;
                }
                let ext_len_bytes = r.read_ue()? as usize;
                let level = r.read_u8(8)?;
                let block_start_bits = r.bits_read();
                let block_total_bits = ext_len_bytes.saturating_mul(8);
                if block_start_bits + block_total_bits > payload_bit_limit {
                    break;
                }

                let parsed = match (level, ext_len_bytes) {
                    (1, len) if len >= 5 => {
                        let min_pq = r.read_u16(12)?;
                        let max_pq = r.read_u16(12)?;
                        let avg_pq = r.read_u16(12)?;
                        DmExtBlock::Level1(ExtLevel1 {
                            min_pq,
                            max_pq,
                            avg_pq,
                        })
                    }
                    (2, len) if len >= 11 => {
                        let target_max_pq = r.read_u16(12)?;
                        let trim_slope = r.read_u16(12)?;
                        let trim_offset = r.read_u16(12)?;
                        let trim_power = r.read_u16(12)?;
                        let trim_chroma_weight = r.read_u16(12)?;
                        let trim_saturation_gain = r.read_u16(12)?;
                        let ms_weight = r.read_i64(13)? as i16;
                        DmExtBlock::Level2(ExtLevel2 {
                            target_max_pq,
                            trim_slope,
                            trim_offset,
                            trim_power,
                            trim_chroma_weight,
                            trim_saturation_gain,
                            ms_weight,
                        })
                    }
                    (4, len) if len >= 3 => {
                        let anchor_pq = r.read_u16(12)?;
                        let anchor_power = r.read_u16(12)?;
                        DmExtBlock::Level4(ExtLevel4 {
                            anchor_pq,
                            anchor_power,
                        })
                    }
                    (5, len) if len >= 7 => {
                        let active_area_left_offset = r.read_u16(13)?;
                        let active_area_right_offset = r.read_u16(13)?;
                        let active_area_top_offset = r.read_u16(13)?;
                        let active_area_bottom_offset = r.read_u16(13)?;
                        DmExtBlock::Level5(ExtLevel5 {
                            active_area_left_offset,
                            active_area_right_offset,
                            active_area_top_offset,
                            active_area_bottom_offset,
                        })
                    }
                    (6, len) if len >= 8 => {
                        let max_display_mastering_luminance = r.read_u16(16)?;
                        let min_display_mastering_luminance = r.read_u16(16)?;
                        let max_content_light_level = r.read_u16(16)?;
                        let max_frame_average_light_level = r.read_u16(16)?;
                        DmExtBlock::Level6(ExtLevel6 {
                            max_display_mastering_luminance,
                            min_display_mastering_luminance,
                            max_content_light_level,
                            max_frame_average_light_level,
                        })
                    }
                    (9, len) if len >= 1 => {
                        let source_primary_index = r.read_u8(8)?;
                        DmExtBlock::Level9(ExtLevel9 {
                            source_primary_index,
                        })
                    }
                    (11, len) if len >= 4 => {
                        let content_type = r.read_u8(8)?;
                        let whitepoint = r.read_u8(8)?;
                        let _reserved = r.read_u8(7)?;
                        let reference_mode_flag = r.read_bit()?;
                        DmExtBlock::Level11(ExtLevel11 {
                            content_type,
                            whitepoint,
                            reference_mode_flag,
                        })
                    }
                    (254, len) if len >= 2 => {
                        let dm_mode = r.read_u8(8)?;
                        let dm_version_index = r.read_u8(8)?;
                        DmExtBlock::Level254(ExtLevel254 {
                            dm_mode,
                            dm_version_index,
                        })
                    }
                    _ => DmExtBlock::Other {
                        level,
                        length_bytes: ext_len_bytes,
                    },
                };

                let consumed = r.bits_read().saturating_sub(block_start_bits);
                if consumed < block_total_bits {
                    r.skip(block_total_bits - consumed)?;
                }
                ext_blocks.push(parsed);
            }
        }

        Ok(Self {
            affected_dm_metadata_id,
            current_dm_metadata_id,
            scene_refresh_flag,
            ycc_to_rgb_coef,
            ycc_to_rgb_offset,
            rgb_to_lms_coef,
            signal_eotf,
            signal_eotf_param0,
            signal_eotf_param1,
            signal_eotf_param2,
            signal_bit_depth,
            signal_color_space,
            signal_chroma_format,
            signal_full_range_flag,
            source_min_pq,
            source_max_pq,
            source_diagonal,
            ext_blocks,
        })
    }
}
