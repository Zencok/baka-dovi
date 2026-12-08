//! Dolby Vision RPU Non-Linear Quantization (`vdr_rpu_data_nlq`) for Profile 7 dual-layer streams.

use super::header::RpuDataHeader;
use crate::{Result, bitreader::BitReader};

/// Per-component NLQ parameters (used when `disable_residual_flag == false`).
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentNlq {
    pub nlq_offset: u64,
    pub vdr_in_max: f64,
    pub linear_deadzone_slope: f64,
    pub linear_deadzone_threshold: f64,
}

/// Complete `vdr_rpu_data_nlq` section.
#[derive(Debug, Clone, PartialEq)]
pub struct RpuDataNlq {
    pub pivots: [u64; 2],
    pub components: [ComponentNlq; 3],
}

fn read_nlq_coef(r: &mut BitReader<'_>, header: &RpuDataHeader) -> Result<f64> {
    if header.coefficient_data_type == 0 {
        let int_part = r.read_ue()?;
        let frac_bits = header.coefficient_log2_denom as usize;
        let frac_part = r.read_u64(frac_bits)?;
        Ok(int_part as f64 + (frac_part as f64) / ((1u64 << frac_bits) as f64))
    } else {
        let bits = r.read_u32(header.coefficient_length())?;
        Ok(f32::from_bits(bits) as f64)
    }
}

impl RpuDataNlq {
    pub fn parse(
        r: &mut BitReader<'_>,
        header: &RpuDataHeader,
        nlq_method_idc: u8,
    ) -> Result<Self> {
        let bl_bits = header.bl_bit_depth();
        let el_bits = header.el_bit_depth();

        let p0 = r.read_u64(bl_bits)?;
        let p1 = p0.saturating_add(r.read_u64(bl_bits)?);

        let mut comps = Vec::with_capacity(3);
        for _ in 0..3 {
            let nlq_offset = r.read_u64(el_bits)?;
            let vdr_in_max = read_nlq_coef(r, header)?;
            let (slope, threshold) = if nlq_method_idc == 0 {
                (read_nlq_coef(r, header)?, read_nlq_coef(r, header)?)
            } else {
                (0.0, 0.0)
            };
            comps.push(ComponentNlq {
                nlq_offset,
                vdr_in_max,
                linear_deadzone_slope: slope,
                linear_deadzone_threshold: threshold,
            });
        }

        let [c0, c1, c2]: [ComponentNlq; 3] = comps.try_into().expect("3 components");
        Ok(Self {
            pivots: [p0, p1],
            components: [c0, c1, c2],
        })
    }
}
