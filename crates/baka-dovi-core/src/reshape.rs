//! Dolby Vision base-layer inverse reshaping engine (Polynomial + 3D MMR).

use crate::rpu::{ComponentMapping, MappingCurve, RpuDataMapping};

/// Evaluates a single 1D or 3D Dolby Vision reshaping curve for one normalized pixel `[y, cb, cr]` in `[0.0, 1.0]`.
#[inline]
pub fn eval_component(mapping: &ComponentMapping, component_idx: usize, ycbcr: [f64; 3]) -> f64 {
    let x = ycbcr[component_idx].clamp(0.0, 1.0);
    if mapping.curves.is_empty() {
        return x;
    }

    // Find piece index `i` such that pivots[i] <= x <= pivots[i+1]
    let mut piece = mapping.curves.len() - 1;
    for i in 0..mapping.curves.len() {
        if i + 1 < mapping.pivots.len() && x <= mapping.pivots[i + 1] {
            piece = i;
            break;
        }
    }

    match &mapping.curves[piece] {
        MappingCurve::Poly { coeffs, .. } => eval_poly(coeffs, x).clamp(0.0, 1.0),
        MappingCurve::Mmr {
            constant, coeffs, ..
        } => eval_mmr(*constant, coeffs, ycbcr).clamp(0.0, 1.0),
    }
}

/// Evaluate polynomial `c[0] + c[1]*x + c[2]*x^2 + ...` using Horner's method.
#[inline]
pub fn eval_poly(coeffs: &[f64], x: f64) -> f64 {
    match coeffs {
        [c0, c1] => c1.mul_add(x, *c0),
        [c0, c1, c2] => c2.mul_add(x, *c1).mul_add(x, *c0),
        _ => {
            let mut acc = 0.0f64;
            for &c in coeffs.iter().rev() {
                acc = acc.mul_add(x, c);
            }
            acc
        }
    }
}

/// Evaluate 3D Multi-variate Multiple Regression (MMR) of order 1..=3.
#[inline]
pub fn eval_mmr(constant: f64, coeffs: &[[f64; 7]], ycbcr: [f64; 3]) -> f64 {
    let [y, u, v] = ycbcr;
    let mut sum = constant;
    let mut yp = y;
    let mut up = u;
    let mut vp = v;

    for row in coeffs {
        let yu = yp * up;
        let yv = yp * vp;
        let uv = up * vp;
        let yuv = yu * vp;
        sum += row[0] * yp
            + row[1] * up
            + row[2] * vp
            + row[3] * yu
            + row[4] * yv
            + row[5] * uv
            + row[6] * yuv;
        yp *= y;
        up *= u;
        vp *= v;
    }
    sum
}

/// Precomputed reshaper for fast CPU evaluation and GPU LUT upload.
#[derive(Debug, Clone)]
pub struct Reshaper {
    mapping: RpuDataMapping,
    /// `true` when component uses only 1D Polynomial curves (can be evaluated via 1D LUT).
    pub is_poly_only: [bool; 3],
    /// Precomputed 256-entry 1D LUT for Poly-only channels.
    pub poly_luts: [[f32; 256]; 3],
}

impl Reshaper {
    pub fn from_mapping(mapping: RpuDataMapping) -> Self {
        let mut is_poly_only = [true; 3];
        let mut poly_luts = [[0.0f32; 256]; 3];
        Self::build_luts(&mapping, &mut is_poly_only, &mut poly_luts);
        Self {
            mapping,
            is_poly_only,
            poly_luts,
        }
    }

    /// Update mapping in-place, skipping 3×256 LUT recomputation when curves are identical.
    pub fn update_mapping(&mut self, mapping: RpuDataMapping) {
        if self.mapping == mapping {
            return;
        }
        Self::build_luts(&mapping, &mut self.is_poly_only, &mut self.poly_luts);
        self.mapping = mapping;
    }

    /// O(256 + P) monotonic-cursor LUT builder (avoids O(256 * P) pivot scans).
    fn build_luts(
        mapping: &RpuDataMapping,
        is_poly_only: &mut [bool; 3],
        poly_luts: &mut [[f32; 256]; 3],
    ) {
        const INV_255: f64 = 1.0 / 255.0;
        for cmp in 0..3 {
            let comp = &mapping.components[cmp];
            let poly_only = comp
                .curves
                .iter()
                .all(|c| matches!(c, MappingCurve::Poly { .. }));
            is_poly_only[cmp] = poly_only;
            if !poly_only {
                continue;
            }
            if comp.curves.is_empty() {
                for (i, slot) in poly_luts[cmp].iter_mut().enumerate() {
                    *slot = (i as f64 * INV_255) as f32;
                }
                continue;
            }
            let last_piece = comp.curves.len() - 1;
            let mut piece = 0usize;
            for (i, slot) in poly_luts[cmp].iter_mut().enumerate() {
                let x = i as f64 * INV_255;
                while piece < last_piece
                    && piece + 1 < comp.pivots.len()
                    && x > comp.pivots[piece + 1]
                {
                    piece += 1;
                }
                if let MappingCurve::Poly { coeffs, .. } = &comp.curves[piece] {
                    *slot = eval_poly(coeffs, x).clamp(0.0, 1.0) as f32;
                }
            }
        }
    }

    pub fn mapping(&self) -> &RpuDataMapping {
        &self.mapping
    }

    /// Reshape a normalized 3-channel pixel `[Y, Cb, Cr]` in `[0.0, 1.0]` into
    /// reshaped IPTPQc2 / YCbCr signal space `[0.0, 1.0]`.
    #[inline]
    pub fn reshape_pixel(&self, ycbcr: [f64; 3]) -> [f64; 3] {
        [
            eval_component(&self.mapping.components[0], 0, ycbcr),
            eval_component(&self.mapping.components[1], 1, ycbcr),
            eval_component(&self.mapping.components[2], 2, ycbcr),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_poly_and_mmr_accurately() {
        assert!((eval_poly(&[0.1, 0.5, 0.25], 0.4) - (0.1 + 0.2 + 0.04)).abs() < 1e-12);
        let mmr = eval_mmr(
            0.05,
            &[[0.5, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]],
            [0.5, 0.5, 0.5],
        );
        assert!((mmr - 0.45).abs() < 1e-12);
    }
}
