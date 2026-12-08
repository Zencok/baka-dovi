//! Dolby Vision RPU reshaping curve mapping (`vdr_rpu_data_mapping`).
//!
//! Supports both 1D piecewise Polynomial curves (order 1–2) and 3D Multi-variate
//! Multiple Regression (MMR, order 1–3) reshaping curves used extensively in
//! Profile 5 `IPTPQc2` chroma channels.

use super::header::RpuDataHeader;
use crate::{DoviError, Result, bitreader::BitReader};

/// Maximum pieces per component in the Dolby Vision RPU specification.
pub const MAX_MAPPING_PIECES: usize = 8;

/// A single piecewise reshaping curve segment for one component (`Y/I`, `Cb/P`, or `Cr/T`).
#[derive(Debug, Clone, PartialEq)]
pub enum MappingCurve {
    /// 1D polynomial: `c[0] + c[1]*x + c[2]*x^2`
    Poly {
        order: u8,
        linear_interp: bool,
        coeffs: Vec<f64>,
    },
    /// 3D MMR of order 1..=3 over normalized `(Y, Cb, Cr)` with 7 terms per order.
    Mmr {
        order: u8,
        constant: f64,
        /// `coeffs[o][k]` for `o in 0..order`, `k in 0..7`.
        coeffs: Vec<[f64; 7]>,
    },
}

/// Complete reshaping mapping for one component (pivots in BL bit-depth domain + pieces).
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentMapping {
    /// Normalized pivot points in `[0.0, 1.0]` (`len == pieces.len() + 1`).
    pub pivots: Vec<f64>,
    /// Raw integer pivot points in BL bit-depth domain.
    pub raw_pivots: Vec<u64>,
    /// Piecewise curve definitions between consecutive pivots.
    pub curves: Vec<MappingCurve>,
}

/// Full 3-component `vdr_rpu_data_mapping`.
#[derive(Debug, Clone, PartialEq)]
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

fn read_coef(r: &mut BitReader<'_>, header: &RpuDataHeader) -> Result<f64> {
    if header.coefficient_data_type == 0 {
        let int_part = r.read_se()?;
        let frac_bits = header.coefficient_log2_denom as usize;
        let frac_part = r.read_u64(frac_bits)?;
        let denom = (1u64 << frac_bits) as f64;
        // Fixed-point signed integer + unsigned fractional bits
        Ok(int_part as f64 + (frac_part as f64) / denom)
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
        let bl_scale = (1u64 << bl_bits) as f64;

        let mut raw_pivots_all: [Vec<u64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut norm_pivots_all: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for cmp in 0..3 {
            let num_pivots_minus2 = r.read_ue()? as usize;
            let num_pivots = num_pivots_minus2 + 2;
            if num_pivots > MAX_MAPPING_PIECES + 1 {
                return Err(DoviError::InvalidSyntax(format!(
                    "component {cmp} has {num_pivots} pivots (max {})",
                    MAX_MAPPING_PIECES + 1
                )));
            }
            let mut raw = Vec::with_capacity(num_pivots);
            let mut norm = Vec::with_capacity(num_pivots);
            let mut acc = 0u64;
            for i in 0..num_pivots {
                let delta = r.read_u64(bl_bits)?;
                acc = if i == 0 {
                    delta
                } else {
                    acc.saturating_add(delta)
                };
                raw.push(acc);
                norm.push((acc as f64 / bl_scale).clamp(0.0, 1.0));
            }
            raw_pivots_all[cmp] = raw;
            norm_pivots_all[cmp] = norm;
        }

        let (nlq_method_idc, nlq_num_pivots_minus2) = if !header.disable_residual_flag {
            (Some(r.read_u8(3)?), Some(0))
        } else {
            (None, None)
        };

        let num_x_partitions = r.read_ue()? + 1;
        let num_y_partitions = r.read_ue()? + 1;

        let mut curves_all: [Vec<MappingCurve>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for cmp in 0..3 {
            let num_pieces = raw_pivots_all[cmp].len().saturating_sub(1);
            let mut cmp_curves = Vec::with_capacity(num_pieces);

            for piece in 0..num_pieces {
                let mapping_idc = r.read_ue()?;
                match mapping_idc {
                    0 => {
                        // Polynomial
                        let order = (r.read_ue()? + 1) as u8;
                        if order > 4 {
                            return Err(DoviError::InvalidSyntax(format!(
                                "invalid poly_order {order}"
                            )));
                        }
                        let mut linear_interp = false;
                        if order == 1 {
                            linear_interp = r.read_bit()?;
                        }
                        if linear_interp {
                            let y_end = read_coef(r, header)?;
                            let x0 = norm_pivots_all[cmp][piece];
                            let x1 = norm_pivots_all[cmp][piece + 1];
                            let y0 = if piece == 0 { 0.0 } else { y_end };
                            let slope = if (x1 - x0).abs() > 1e-9 {
                                (y_end - y0) / (x1 - x0)
                            } else {
                                0.0
                            };
                            let intercept = y0 - slope * x0;
                            cmp_curves.push(MappingCurve::Poly {
                                order: 1,
                                linear_interp: true,
                                coeffs: vec![intercept, slope],
                            });
                        } else {
                            let mut coeffs = Vec::with_capacity((order as usize) + 1);
                            for _ in 0..=order {
                                coeffs.push(read_coef(r, header)?);
                            }
                            cmp_curves.push(MappingCurve::Poly {
                                order,
                                linear_interp: false,
                                coeffs,
                            });
                        }
                    }
                    1 => {
                        // MMR
                        let order = r.read_u8(2)? + 1;
                        if !(1..=3).contains(&order) {
                            return Err(DoviError::InvalidSyntax(format!(
                                "invalid mmr_order {order}"
                            )));
                        }
                        let constant = read_coef(r, header)?;
                        let mut coeffs = Vec::with_capacity(order as usize);
                        for _ in 0..order {
                            let mut row = [0.0f64; 7];
                            for slot in &mut row {
                                *slot = read_coef(r, header)?;
                            }
                            coeffs.push(row);
                        }
                        cmp_curves.push(MappingCurve::Mmr {
                            order,
                            constant,
                            coeffs,
                        });
                    }
                    other => {
                        return Err(DoviError::Unsupported(format!(
                            "unsupported mapping_idc {other}"
                        )));
                    }
                }
            }
            curves_all[cmp] = cmp_curves;
        }

        let [rp0, rp1, rp2] = raw_pivots_all;
        let [np0, np1, np2] = norm_pivots_all;
        let [c0, c1, c2] = curves_all;

        Ok(Self {
            vdr_rpu_id,
            mapping_color_space,
            mapping_chroma_format_idc,
            nlq_method_idc,
            nlq_num_pivots_minus2,
            num_x_partitions,
            num_y_partitions,
            components: [
                ComponentMapping {
                    pivots: np0,
                    raw_pivots: rp0,
                    curves: c0,
                },
                ComponentMapping {
                    pivots: np1,
                    raw_pivots: rp1,
                    curves: c1,
                },
                ComponentMapping {
                    pivots: np2,
                    raw_pivots: rp2,
                    curves: c2,
                },
            ],
        })
    }
}
