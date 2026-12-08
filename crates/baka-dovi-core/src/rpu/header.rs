//! Dolby Vision RPU data header (`rpu_data_header`).

use crate::{DoviError, Result, bitreader::BitReader};

/// Parsed `rpu_data_header` for Dolby Vision Profiles 5, 7, and 8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpuDataHeader {
    pub rpu_type: u8,
    pub rpu_format: u16,
    pub vdr_rpu_profile: u8,
    pub vdr_rpu_level: u8,
    pub vdr_seq_info_present_flag: bool,
    pub chroma_resampling_explicit_filter_flag: bool,
    pub coefficient_data_type: u8,
    pub coefficient_log2_denom: u64,
    pub vdr_rpu_normalized_idc: u8,
    pub bl_video_full_range_flag: bool,
    pub bl_bit_depth_minus8: u64,
    pub el_bit_depth_minus8: u64,
    pub vdr_bit_depth_minus8: u64,
    pub spatial_resampling_filter_flag: bool,
    pub el_spatial_resampling_filter_flag: bool,
    pub disable_residual_flag: bool,
    pub vdr_dm_metadata_present_flag: bool,
    pub use_prev_vdr_rpu_flag: bool,
    pub prev_vdr_rpu_id: u64,
}

impl RpuDataHeader {
    #[inline]
    pub fn bl_bit_depth(&self) -> usize {
        (self.bl_bit_depth_minus8 as usize).saturating_add(8)
    }

    #[inline]
    pub fn el_bit_depth(&self) -> usize {
        (self.el_bit_depth_minus8 as usize).saturating_add(8)
    }

    #[inline]
    pub fn vdr_bit_depth(&self) -> usize {
        (self.vdr_bit_depth_minus8 as usize).saturating_add(8)
    }

    #[inline]
    pub fn coefficient_length(&self) -> usize {
        if self.coefficient_data_type == 0 {
            self.coefficient_log2_denom as usize
        } else {
            32
        }
    }

    /// Infer the Dolby Vision profile (`5`, `7`, or `8`) from the RPU header & color space.
    pub fn inferred_profile(&self, dm_signal_color_space: Option<u8>) -> u8 {
        if !self.disable_residual_flag {
            7
        } else if self.bl_video_full_range_flag || dm_signal_color_space == Some(2) {
            5
        } else {
            8
        }
    }

    pub fn parse(r: &mut BitReader<'_>) -> Result<Self> {
        let rpu_type = r.read_u8(6)?;
        if rpu_type != 2 {
            return Err(DoviError::Unsupported(format!(
                "unsupported rpu_type {rpu_type} (expected 2)"
            )));
        }
        let rpu_format = r.read_u16(11)?;
        let vdr_rpu_profile = r.read_u8(4)?;
        let vdr_rpu_level = r.read_u8(4)?;

        let vdr_seq_info_present_flag = r.read_bit()?;
        let mut chroma_resampling_explicit_filter_flag = false;
        let mut coefficient_data_type = 0u8;
        let mut coefficient_log2_denom = 23u64;
        let mut vdr_rpu_normalized_idc = 1u8;
        let mut bl_video_full_range_flag = false;
        let mut bl_bit_depth_minus8 = 2u64;
        let mut el_bit_depth_minus8 = 2u64;
        let mut vdr_bit_depth_minus8 = 4u64;
        let mut spatial_resampling_filter_flag = false;
        let mut el_spatial_resampling_filter_flag = false;
        let mut disable_residual_flag = true;

        if vdr_seq_info_present_flag {
            chroma_resampling_explicit_filter_flag = r.read_bit()?;
            coefficient_data_type = r.read_u8(2)?;
            if coefficient_data_type == 0 {
                coefficient_log2_denom = r.read_ue()?;
                if coefficient_log2_denom > 32 {
                    return Err(DoviError::InvalidSyntax(format!(
                        "coefficient_log2_denom {coefficient_log2_denom} out of range"
                    )));
                }
            }
            vdr_rpu_normalized_idc = r.read_u8(2)?;
            bl_video_full_range_flag = r.read_bit()?;

            if (rpu_format & 0x700) == 0 {
                bl_bit_depth_minus8 = r.read_ue()?;
                el_bit_depth_minus8 = r.read_ue()?;
                vdr_bit_depth_minus8 = r.read_ue()?;
                if bl_bit_depth_minus8 > 8 || el_bit_depth_minus8 > 8 || vdr_bit_depth_minus8 > 8 {
                    return Err(DoviError::InvalidSyntax("invalid RPU bit depth".into()));
                }
                spatial_resampling_filter_flag = r.read_bit()?;
                let _reserved_zero_3bits = r.read_u8(3)?;
                el_spatial_resampling_filter_flag = r.read_bit()?;
                disable_residual_flag = r.read_bit()?;
            }
        }

        let vdr_dm_metadata_present_flag = r.read_bit()?;
        let use_prev_vdr_rpu_flag = r.read_bit()?;
        let prev_vdr_rpu_id = if use_prev_vdr_rpu_flag {
            r.read_ue()?
        } else {
            0
        };

        Ok(Self {
            rpu_type,
            rpu_format,
            vdr_rpu_profile,
            vdr_rpu_level,
            vdr_seq_info_present_flag,
            chroma_resampling_explicit_filter_flag,
            coefficient_data_type,
            coefficient_log2_denom,
            vdr_rpu_normalized_idc,
            bl_video_full_range_flag,
            bl_bit_depth_minus8,
            el_bit_depth_minus8,
            vdr_bit_depth_minus8,
            spatial_resampling_filter_flag,
            el_spatial_resampling_filter_flag,
            disable_residual_flag,
            vdr_dm_metadata_present_flag,
            use_prev_vdr_rpu_flag,
            prev_vdr_rpu_id,
        })
    }
}
