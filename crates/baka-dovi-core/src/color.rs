//! Dolby Vision color-space transforms (IPTPQc2 -> LMS -> BT.2020 -> BT.709),
//! ST 2084 PQ EOTF/OETF, HLG EOTF, and ITU-R BT.2390 dynamic L1 tone mapping.

use crate::rpu::VdrDmData;

// SMPTE ST 2084 PQ constants
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = (2523.0 / 4096.0) * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = (2413.0 / 4096.0) * 32.0;
const PQ_C3: f64 = (2392.0 / 4096.0) * 32.0;

/// Dolby Vision BT.2020-referred Hunt-Pointer-Estevez inverse LMS -> linear BT.2020 RGB 3x3 matrix.
///
/// In Profile 5 (`IPTPQc2`), the RPU's `rgb_to_lms_matrix` stores the inverse cross-talk
/// matrix (`M_ct^-1`, e.g. `c = 0.02` -> diag `1.0425`, off-diag `-0.0213`), so the full
/// linear decode matrix is `DOVI_HPE_LMS_TO_BT2020 * rgb_to_lms_matrix`.
pub const DOVI_HPE_LMS_TO_BT2020: [[f64; 3]; 3] = [
    [
        3.064_396_767_855_625,
        -2.165_961_226_711_146,
        0.101_557_414_886_903_6,
    ],
    [
        -0.656_131_305_402_615_5,
        1.785_569_412_983_412,
        -0.129_439_510_301_470_4,
    ],
    [
        0.017_360_633_500_538_487,
        -0.047_244_531_564_539_94,
        1.029_889_469_975_770_5,
    ],
];

/// Standard ITU-R BT.2020 linear RGB -> BT.709 linear RGB 3x3 matrix.
pub const BT2020_TO_BT709: [[f64; 3]; 3] = [
    [
        1.660_491_002_108_435_4,
        -0.587_641_138_788_549_5,
        -0.072_849_863_319_885_88,
    ],
    [
        -0.124_550_474_521_590_74,
        1.132_899_897_125_960_3,
        -0.008_349_422_604_369_477,
    ],
    [
        -0.018_150_763_354_905_303,
        -0.100_578_898_008_007_39,
        1.118_729_661_362_912_7,
    ],
];

/// Standard ITU-R BT.2020 non-constant luminance YCbCr -> RGB matrix (full-range offsets applied separately).
pub const BT2020_YCBCR_TO_RGB: [[f64; 3]; 3] = [
    [1.0, 0.0, 1.474_6],
    [1.0, -0.164_553_126_843_66, -0.571_353_126_843_66],
    [1.0, 1.881_4, 0.0],
];

/// Target display output mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutputTarget {
    /// Standard Dynamic Range sRGB / BT.709 display (typically `peak_nits = 203.0`).
    SdrBt709 { peak_nits: f64 },
    /// High Dynamic Range HDR10 (BT.2020 + ST 2084 PQ) display (e.g. `peak_nits = 1000.0`).
    Hdr10Bt2020 { peak_nits: f64 },
    /// Scene-referred linear BT.2020 RGB normalized so `1.0 == 10_000 nits`.
    LinearBt2020,
}

impl Default for OutputTarget {
    fn default() -> Self {
        Self::SdrBt709 { peak_nits: 203.0 }
    }
}

/// SMPTE ST 2084 PQ EOTF: maps non-linear PQ `[0.0, 1.0]` -> linear luminance `[0.0, 1.0]` (`1.0 == 10,000 nits`).
#[inline]
pub fn pq_eotf(e: f64) -> f64 {
    let e = e.clamp(0.0, 1.0);
    let ep = e.powf(1.0 / PQ_M2);
    let num = (ep - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * ep).max(1e-12);
    (num / den).powf(1.0 / PQ_M1)
}

/// SMPTE ST 2084 PQ OETF: maps linear luminance `[0.0, 1.0]` (`1.0 == 10,000 nits`) -> PQ `[0.0, 1.0]`.
#[inline]
pub fn pq_oetf(y: f64) -> f64 {
    let y = y.clamp(0.0, 1.0);
    let ym = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym)).powf(PQ_M2)
}

/// Convert 12-bit Dolby Vision PQ integer `[0, 4095]` to nits `[0.0, 10000.0]`.
#[inline]
pub fn pq12_to_nits(pq12: u16) -> f64 {
    pq_eotf(pq12.min(4095) as f64 / 4095.0) * 10_000.0
}

/// Convert nits `[0.0, 10000.0]` to normalized PQ `[0.0, 1.0]`.
#[inline]
pub fn nits_to_pq(nits: f64) -> f64 {
    pq_oetf((nits / 10_000.0).clamp(0.0, 1.0))
}

/// Standard sRGB OETF (linear `[0.0, 1.0]` -> display sRGB `[0.0, 1.0]`).
#[inline]
pub fn linear_to_srgb(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Invert a 3x3 matrix; returns `None` if singular.
pub fn invert_mat3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

#[inline]
pub fn mul_mat3_mat3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
pub fn mul_mat3_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// ITU-R BT.2390 Hermite spline EETF in PQ domain.
///
/// Maps input PQ luminance `e` from `[src_min_pq, src_max_pq]` into `[0.0, dst_max_pq]`.
#[inline]
pub fn bt2390_eetf_pq(e: f64, src_min_pq: f64, src_max_pq: f64, dst_max_pq: f64) -> f64 {
    let span = (src_max_pq - src_min_pq).max(1e-5);
    let e1 = ((e - src_min_pq) / span).clamp(0.0, 1.0);
    let max_lum = ((dst_max_pq - src_min_pq) / span).clamp(0.0, 1.0);
    if max_lum >= 1.0 {
        return e.clamp(0.0, dst_max_pq);
    }
    let ks = 1.5 * max_lum - 0.5;
    let e2 = if e1 < ks {
        e1
    } else {
        let t = ((e1 - ks) / (1.0 - ks).max(1e-6)).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        (2.0 * t3 - 3.0 * t2 + 1.0) * ks
            + (t3 - 2.0 * t2 + t) * (1.0 - ks)
            + (-2.0 * t3 + 3.0 * t2) * max_lum
    };
    (e2 * span + src_min_pq).clamp(0.0, dst_max_pq)
}

/// Per-frame Dolby Vision color conversion parameters derived from `VdrDmData`.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorParams {
    pub signal_color_space: u8,
    pub ycc_to_rgb: [[f64; 3]; 3],
    pub ycc_offset: [f64; 3],
    pub lms_to_bt2020: [[f64; 3]; 3],
    pub scene_min_pq: f64,
    pub scene_max_pq: f64,
    pub scene_avg_pq: f64,
}

impl ColorParams {
    /// Build frame color parameters from parsed `VdrDmData`.
    pub fn from_dm(dm: &VdrDmData) -> Self {
        let (min_pq12, max_pq12, avg_pq12) = if let Some(l1) = dm.level1() {
            (l1.min_pq, l1.max_pq, l1.avg_pq)
        } else {
            (dm.source_min_pq, dm.source_max_pq, 2048)
        };
        Self::from_raw_fields(
            dm.signal_color_space,
            dm.ycc_to_rgb_matrix(),
            dm.ycc_to_rgb_offset_f64(),
            dm.rgb_to_lms_matrix(),
            min_pq12,
            max_pq12,
            avg_pq12,
        )
    }

    /// Build frame color parameters directly from parsed DM matrices & PQ bounds (zero allocation).
    pub fn from_raw_fields(
        signal_color_space: u8,
        ycc_to_rgb: [[f64; 3]; 3],
        ycc_offset: [f64; 3],
        rgb_to_lms: [[f64; 3]; 3],
        min_pq12: u16,
        max_pq12: u16,
        avg_pq12: u16,
    ) -> Self {
        // Profile 5 IPTPQc2: RPU `rgb_to_lms` carries the linear LMS inverse cross-talk
        // matrix, followed by BT.2020 HPE LMS -> linear BT.2020 RGB.
        let lms_to_bt2020 = mul_mat3_mat3(DOVI_HPE_LMS_TO_BT2020, rgb_to_lms);
        let scene_min_pq = (min_pq12 as f64 / 4095.0).clamp(0.0, 0.2);
        let scene_max_pq = (max_pq12 as f64 / 4095.0).clamp(0.5, 1.0);
        let scene_avg_pq = (avg_pq12 as f64 / 4095.0).clamp(scene_min_pq, scene_max_pq);

        Self {
            signal_color_space,
            ycc_to_rgb,
            ycc_offset,
            lms_to_bt2020,
            scene_min_pq,
            scene_max_pq,
            scene_avg_pq,
        }
    }

    /// Transform a reshaped pixel `[c0, c1, c2]` in `[0.0, 1.0]` to linear BT.2020 RGB
    /// (`1.0 == 10,000 nits`).
    pub fn to_linear_bt2020(&self, reshaped: [f64; 3]) -> [f64; 3] {
        let shifted = [
            reshaped[0] - self.ycc_offset[0],
            reshaped[1] - self.ycc_offset[1],
            reshaped[2] - self.ycc_offset[2],
        ];
        if self.signal_color_space == 2 {
            // Profile 5 IPTPQc2:
            // 1. IPTPQc2 -> LMS_PQ via ycc_to_rgb matrix
            let lms_pq = mul_mat3_vec3(self.ycc_to_rgb, shifted);
            // 2. PQ EOTF -> linear LMS
            let lms_lin = [pq_eotf(lms_pq[0]), pq_eotf(lms_pq[1]), pq_eotf(lms_pq[2])];
            // 3. LMS -> linear BT.2020 RGB
            let rgb = mul_mat3_vec3(self.lms_to_bt2020, lms_lin);
            [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)]
        } else {
            // Profile 8.1 / 7: YCbCr BT.2020 PQ -> non-linear RGB PQ -> linear BT.2020
            let rgb_pq = mul_mat3_vec3(
                BT2020_YCBCR_TO_RGB,
                [reshaped[0], reshaped[1] - 0.5, reshaped[2] - 0.5],
            );
            [pq_eotf(rgb_pq[0]), pq_eotf(rgb_pq[1]), pq_eotf(rgb_pq[2])]
        }
    }

    /// Full color + dynamic BT.2390 tone-mapping conversion from reshaped `[c0, c1, c2]`
    /// to the requested display `OutputTarget` in `[0.0, 1.0]`.
    pub fn render_pixel(&self, reshaped: [f64; 3], target: OutputTarget) -> [f64; 3] {
        let lin2020 = self.to_linear_bt2020(reshaped);
        match target {
            OutputTarget::LinearBt2020 => lin2020,
            OutputTarget::Hdr10Bt2020 { peak_nits } => {
                let dst_max_pq = nits_to_pq(peak_nits);
                let mapped = tone_map_linear_bt2020(
                    lin2020,
                    self.scene_min_pq,
                    self.scene_max_pq,
                    dst_max_pq,
                );
                [pq_oetf(mapped[0]), pq_oetf(mapped[1]), pq_oetf(mapped[2])]
            }
            OutputTarget::SdrBt709 { peak_nits } => {
                let dst_max_pq = nits_to_pq(peak_nits);
                let mapped2020 = tone_map_linear_bt2020(
                    lin2020,
                    self.scene_min_pq,
                    self.scene_max_pq,
                    dst_max_pq,
                );
                let scale = 10_000.0 / peak_nits.max(80.0);
                let sdr2020 = [
                    mapped2020[0] * scale,
                    mapped2020[1] * scale,
                    mapped2020[2] * scale,
                ];
                let lin709 = mul_mat3_vec3(BT2020_TO_BT709, sdr2020);
                [
                    linear_to_srgb(lin709[0]),
                    linear_to_srgb(lin709[1]),
                    linear_to_srgb(lin709[2]),
                ]
            }
        }
    }
}

/// Luminance-preserving BT.2390 tone mapping on linear BT.2020 RGB (`1.0 == 10,000 nits`).
#[inline]
fn tone_map_linear_bt2020(
    rgb: [f64; 3],
    src_min_pq: f64,
    src_max_pq: f64,
    dst_max_pq: f64,
) -> [f64; 3] {
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    if max_c <= 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let e_in = pq_oetf(max_c);
    let e_out = bt2390_eetf_pq(e_in, src_min_pq, src_max_pq, dst_max_pq);
    let y_out = pq_eotf(e_out);
    let gain = y_out / max_c;
    [
        (rgb[0] * gain).max(0.0),
        (rgb[1] * gain).max(0.0),
        (rgb[2] * gain).max(0.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_roundtrips_accurately() {
        for nits in [0.005, 1.0, 100.0, 203.0, 1000.0, 4000.0, 10_000.0] {
            let pq = nits_to_pq(nits);
            let back = pq_eotf(pq) * 10_000.0;
            assert!((back - nits).abs() < 1e-3, "nits={nits} back={back}");
        }
    }

    #[test]
    fn bt2390_maps_peak_into_sdr_range() {
        let dst = nits_to_pq(203.0);
        let mapped = bt2390_eetf_pq(nits_to_pq(4000.0), 0.0, nits_to_pq(4000.0), dst);
        assert!(mapped <= dst + 1e-6);
    }
}
