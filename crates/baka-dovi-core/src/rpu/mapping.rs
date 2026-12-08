//! Dolby Vision RPU reshaping curve mapping (`vdr_rpu_data_mapping`).
//!
//! Stored completely inline on the stack (zero heap allocations per RPU frame) for both
//! 1D piecewise Polynomial curves (order 1–4) and 3D Multi-variate Multiple Regression
//! (MMR, order 1–3) reshaping curves.

use super::header::RpuDataHeader;
use crate::{DoviError, Result, bitreader::BitReader};

/// Maximum pieces per component in the Dolby Vision RPU specification.
pub const MAX_MAPPING_PIECES: usize = 8;
/// Maximum pivots per component (`MAX_MAPPING_PIECES + 1`).
pub const MAX_MAPPING_PIVOTS: usize = MAX_MAPPING_PIECES + 1;

/// A single piecewise reshaping curve segment for one component (`Y/I`, `Cb/P`, or `Cr/T`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MappingCurve {
    /// 1D polynomial: `c[0] + c[1]*x + c[2]*x^2 + ...` (up to order 4 -> 5 coefficients inline).
    Poly {
        order: u8,
        linear_interp: bool,
        coeffs: [f64; 5],
    },
    /// 3D MMR of order 1..=3 over normalized `(Y, Cb, Cr)` with 7 terms per order inline.
    Mmr {
        order: u8,
        constant: f64,
        coeffs: [[f64; 7]; 3],
    },
}

impl Default for MappingCurve {
    fn default() -> Self {
        Self::Poly {
            order: 1,
            linear_interp: false,
            coeffs: [0.0, 1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl MappingCurve {
    /// Active polynomial coefficients slice (`0..=order`), or empty if MMR.
    #[inline]
    pub fn poly_coeffs(&self) -> &[f64] {
        match self {
            Self::Poly { order, coeffs, .. } => &coeffs[..((*order as usize) + 1).min(5)],
            Self::Mmr { .. } => &[],
        }
    }

    /// Active MMR coefficient rows (`0..order`), or empty if Polynomial.
    #[inline]
    pub fn mmr_coeffs(&self) -> &[[f64; 7]] {
        match self {
            Self::Mmr { order, coeffs, .. } => &coeffs[..(*order as usize).min(3)],
            Self::Poly { .. } => &[],
        }
    }
}

/// Complete reshaping mapping for one component, stored completely inline (zero heap allocs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComponentMapping {
    pivots_buf: [f64; MAX_MAPPING_PIVOTS],
    raw_pivots_buf: [u64; MAX_MAPPING_PIVOTS],
    curves_buf: [MappingCurve; MAX_MAPPING_PIECES],
    num_pieces: u8,
}

impl Default for ComponentMapping {
    fn default() -> Self {
        Self {
            pivots_buf: [0.0; MAX_MAPPING_PIVOTS],
            raw_pivots_buf: [0; MAX_MAPPING_PIVOTS],
            curves_buf: [MappingCurve::default(); MAX_MAPPING_PIECES],
            num_pieces: 0,
        }
    }
}

impl ComponentMapping {
    /// Normalized pivot points in `[0.0, 1.0]` (`len == curves().len() + 1`).
    #[inline]
    pub fn pivots(&self) -> &[f64] {
        let n = (self.num_pieces as usize + 1).min(MAX_MAPPING_PIVOTS);
        &self.pivots_buf[..n]
    }

    /// Raw integer pivot points in BL bit-depth domain.
    #[inline]
    pub fn raw_pivots(&self) -> &[u64] {
        let n = (self.num_pieces as usize + 1).min(MAX_MAPPING_PIVOTS);
        &self.raw_pivots_buf[..n]
    }

    /// Active piecewise curve definitions between consecutive pivots.
    #[inline]
    pub fn curves(&self) -> &[MappingCurve] {
        let n = (self.num_pieces as usize).min(MAX_MAPPING_PIECES);
        &self.curves_buf[..n]
    }
}

/// Full 3-component `vdr_rpu_data_mapping` (zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RpuDataMapping {
    pub vdr_rpu_id: u64,
    pub mapping_color_space: u8,
    pub mapping_chroma_format_idc: u8,
    pub nlq_method_idc: Option<u8>,
    pub nlq_num_pivots_minus2: Option<u8>,
    pub num_x_partitions: u64,
    pub num_y_partitions: u64,
    pub components: [ComponentMapping; 3],
}

#[inline]
fn read_coef(r: &mut BitReader<'_>, header: &RpuDataHeader, inv_denom: f64) -> Result<f64> {
    if header.coefficient_data_type == 0 {
        let int_part = r.read_se()?;
        let frac_bits = header.coefficient_log2_denom as usize;
        let frac_part = r.read_u64(frac_bits)?;
        Ok((frac_part as f64).mul_add(inv_denom, int_part as f64))
    } else {
        let bits = r.read_u32(header.coefficient_length())?;
        Ok(f32::from_bits(bits) as f64)
    }
}

impl RpuDataMapping {
    pub fn parse(r: &mut BitReader<'_>, header: &RpuDataHeader) -> Result<Self> {
        let vdr_rpu_id = r.read_ue()?;
        let mapping_color_space = r.read_ue()? as u8;
        let mapping_chroma_format_idc = r.read_ue()? as u8;

        let bl_bits = header.bl_bit_depth();
        let inv_bl_scale = 1.0 / (1u64 << bl_bits) as f64;
        let inv_denom = 1.0 / (1u64 << (header.coefficient_log2_denom as usize)) as f64;

        let mut components = [ComponentMapping::default(); 3];

        for (cmp, comp) in components.iter_mut().enumerate() {
            let num_pivots_minus2 = r.read_ue()? as usize;
            let num_pivots = num_pivots_minus2 + 2;
            if num_pivots > MAX_MAPPING_PIVOTS {
                return Err(DoviError::InvalidSyntax(format!(
                    "component {cmp} has {num_pivots} pivots (max {MAX_MAPPING_PIVOTS})"
                )));
            }
            comp.num_pieces = (num_pivots - 1) as u8;
            let mut acc = 0u64;
            for i in 0..num_pivots {
                let delta = r.read_u64(bl_bits)?;
                acc = if i == 0 {
                    delta
                } else {
                    acc.saturating_add(delta)
                };
                comp.raw_pivots_buf[i] = acc;
                comp.pivots_buf[i] = (acc as f64 * inv_bl_scale).clamp(0.0, 1.0);
            }
        }

        let (nlq_method_idc, nlq_num_pivots_minus2) = if !header.disable_residual_flag {
            (Some(r.read_u8(3)?), Some(0))
        } else {
            (None, None)
        };

        let num_x_partitions = r.read_ue()? + 1;
        let num_y_partitions = r.read_ue()? + 1;

        for comp in &mut components {
            let num_pieces = comp.num_pieces as usize;
            for piece in 0..num_pieces {
                let mapping_idc = r.read_ue()?;
                match mapping_idc {
                    0 => {
                        let order = (r.read_ue()? + 1) as u8;
                        if order > 4 {
                            return Err(DoviError::InvalidSyntax(format!(
                                "invalid poly_order {order}"
                            )));
                        }
                        let linear_interp = if order == 1 { r.read_bit()? } else { false };
                        let mut coeffs = [0.0f64; 5];
                        if linear_interp {
                            let y_end = read_coef(r, header, inv_denom)?;
                            let x0 = comp.pivots_buf[piece];
                            let x1 = comp.pivots_buf[piece + 1];
                            let y0 = if piece == 0 { 0.0 } else { y_end };
                            let slope = if (x1 - x0).abs() > 1e-9 {
                                (y_end - y0) / (x1 - x0)
                            } else {
                                0.0
                            };
                            coeffs[0] = y0 - slope * x0;
                            coeffs[1] = slope;
                        } else {
                            for slot in coeffs.iter_mut().take((order as usize) + 1) {
                                *slot = read_coef(r, header, inv_denom)?;
                            }
                        }
                        comp.curves_buf[piece] = MappingCurve::Poly {
                            order,
                            linear_interp,
                            coeffs,
                        };
                    }
                    1 => {
                        let order = r.read_u8(2)? + 1;
                        if !(1..=3).contains(&order) {
                            return Err(DoviError::InvalidSyntax(format!(
                                "invalid mmr_order {order}"
                            )));
                        }
                        let constant = read_coef(r, header, inv_denom)?;
                        let mut coeffs = [[0.0f64; 7]; 3];
                        for row in coeffs.iter_mut().take(order as usize) {
                            for slot in row.iter_mut() {
                                *slot = read_coef(r, header, inv_denom)?;
                            }
                        }
                        comp.curves_buf[piece] = MappingCurve::Mmr {
                            order,
                            constant,
                            coeffs,
                        };
                    }
                    other => {
                        return Err(DoviError::Unsupported(format!(
                            "unsupported mapping_idc {other}"
                        )));
                    }
                }
            }
        }

        Ok(Self {
            vdr_rpu_id,
            mapping_color_space,
            mapping_chroma_format_idc,
            nlq_method_idc,
            nlq_num_pivots_minus2,
            num_x_partitions,
            num_y_partitions,
            components,
        })
    }
}
