//! Zero-copy GPU integration: std140 uniform buffer packing and production WGSL
//! fragment shader for `wgpu` (DX12 / Metal / Vulkan) P010 Dolby Vision rendering.

use crate::{
    color::{BT2020_TO_BT709, ColorParams, OutputTarget, nits_to_pq},
    reshape::Reshaper,
    rpu::MappingCurve,
};

/// Production WGSL shader performing:
/// 1. 10-bit P010 (`R16Unorm` Y + `Rg16Unorm` UV) sampling
/// 2. Per-channel Poly LUT / 3D MMR (orders 1–3) inverse reshaping
/// 3. Profile 5 `IPTPQc2 -> LMS_PQ -> PQ EOTF -> BT.2020` OR Profile 8 `YCbCr -> BT.2020`
/// 4. Dynamic Level 1 ITU-R BT.2390 EETF tone mapping
/// 5. Gamut mapping (`BT.2020 -> BT.709` + sRGB OETF) or HDR10 PQ passthrough
pub const DOVI_RENDER_WGSL: &str = r#"
struct DoviUniforms {
    // 3x3 matrices padded to 3 x vec4<f32> (std140)
    ycc_to_rgb_0: vec4<f32>,
    ycc_to_rgb_1: vec4<f32>,
    ycc_to_rgb_2: vec4<f32>,
    lms_to_bt2020_0: vec4<f32>,
    lms_to_bt2020_1: vec4<f32>,
    lms_to_bt2020_2: vec4<f32>,
    bt2020_to_bt709_0: vec4<f32>,
    bt2020_to_bt709_1: vec4<f32>,
    bt2020_to_bt709_2: vec4<f32>,
    // xyz = ycc_offset, w = signal_color_space (2.0 = Profile 5 IPTPQc2)
    ycc_offset_and_cs: vec4<f32>,
    // x = scene_min_pq, y = scene_max_pq, z = dst_max_pq, w = inv_span (1.0 / max(scene_max - scene_min, 1e-5))
    tone_params: vec4<f32>,
    // x = output_mode (0=SDR sRGB, 1=HDR10 PQ, 2=Linear BT2020), y/z/w = is_poly_only[0..3]
    mode_and_poly_flags: vec4<f32>,
    // Precomputed 256-entry 1D Poly reshaping LUTs (packed as 64 x vec4 per channel)
    poly_lut_y: array<vec4<f32>, 64>,
    poly_lut_cb: array<vec4<f32>, 64>,
    poly_lut_cr: array<vec4<f32>, 64>,
    // Active 3D MMR fallback parameters for Cb (channel 1) and Cr (channel 2):
    // [constant, order, 0, 0] + up to 3 orders x 7 coefficients packed in 6 x vec4<f32>
    mmr_cb_meta: vec4<f32>,
    mmr_cb_coefs: array<vec4<f32>, 6>,
    mmr_cr_meta: vec4<f32>,
    mmr_cr_coefs: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> u: DoviUniforms;
@group(0) @binding(1) var tex_y: texture_2d<f32>;
@group(0) @binding(2) var tex_uv: texture_2d<f32>;
@group(0) @binding(3) var tex_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, -y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (y + 1.0) * 0.5);
    return out;
}

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const INV_PQ_M1: f32 = 6.277394636015326;
const INV_PQ_M2: f32 = 0.012683313515655966;
const INV_SRGB_GAMMA: f32 = 0.4166666666666667;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

fn pq_eotf(e: vec3<f32>) -> vec3<f32> {
    let ec = clamp(e, vec3<f32>(0.0), vec3<f32>(1.0));
    let ep = pow(ec, vec3<f32>(INV_PQ_M2));
    let num = max(ep - vec3<f32>(PQ_C1), vec3<f32>(0.0));
    let den = max(vec3<f32>(PQ_C2) - vec3<f32>(PQ_C3) * ep, vec3<f32>(1e-6));
    return pow(num / den, vec3<f32>(INV_PQ_M1));
}

fn pq_oetf_scalar(y: f32) -> f32 {
    let ym = pow(clamp(y, 0.0, 1.0), PQ_M1);
    return pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), PQ_M2);
}

fn pq_eotf_scalar(e: f32) -> f32 {
    let ep = pow(clamp(e, 0.0, 1.0), INV_PQ_M2);
    let num = max(ep - PQ_C1, 0.0);
    let den = max(PQ_C2 - PQ_C3 * ep, 1e-6);
    return pow(num / den, INV_PQ_M1);
}

fn sample_lut_y(x: f32) -> f32 {
    let f = clamp(x, 0.0, 1.0) * 255.0;
    let i0 = u32(floor(f));
    let i1 = min(i0 + 1u, 255u);
    let t = fract(f);
    let v0 = u.poly_lut_y[i0 >> 2u][i0 & 3u];
    let v1 = u.poly_lut_y[i1 >> 2u][i1 & 3u];
    return mix(v0, v1, t);
}

fn sample_lut_cb(x: f32) -> f32 {
    let f = clamp(x, 0.0, 1.0) * 255.0;
    let i0 = u32(floor(f));
    let i1 = min(i0 + 1u, 255u);
    let t = fract(f);
    let v0 = u.poly_lut_cb[i0 >> 2u][i0 & 3u];
    let v1 = u.poly_lut_cb[i1 >> 2u][i1 & 3u];
    return mix(v0, v1, t);
}

fn sample_lut_cr(x: f32) -> f32 {
    let f = clamp(x, 0.0, 1.0) * 255.0;
    let i0 = u32(floor(f));
    let i1 = min(i0 + 1u, 255u);
    let t = fract(f);
    let v0 = u.poly_lut_cr[i0 >> 2u][i0 & 3u];
    let v1 = u.poly_lut_cr[i1 >> 2u][i1 & 3u];
    return mix(v0, v1, t);
}

fn eval_mmr(mmr_meta: vec4<f32>, c: array<vec4<f32>, 6>, yuv: vec3<f32>) -> f32 {
    let order = i32(mmr_meta.y + 0.5);
    var sum = mmr_meta.x;
    var p = yuv;
    for (var o = 0; o < 3; o = o + 1) {
        if (o >= order) { break; }
        let base = o * 2;
        let a = c[base];
        let b = c[base + 1];
        let yu = p.x * p.y;
        let yv = p.x * p.z;
        let uv = p.y * p.z;
        let yuv_p = yu * p.z;
        sum = sum + a.x * p.x + a.y * p.y + a.z * p.z + a.w * yu + b.x * yv + b.y * uv + b.z * yuv_p;
        p = p * yuv;
    }
    return clamp(sum, 0.0, 1.0);
}

fn bt2390_eetf(e: f32, src_min: f32, inv_span: f32, span: f32, dst_max: f32) -> f32 {
    let e1 = clamp((e - src_min) * inv_span, 0.0, 1.0);
    let max_lum = clamp((dst_max - src_min) * inv_span, 0.0, 1.0);
    if (max_lum >= 1.0) { return clamp(e, 0.0, dst_max); }
    let ks = 1.5 * max_lum - 0.5;
    var e2 = e1;
    if (e1 >= ks) {
        let t = clamp((e1 - ks) / max(1.0 - ks, 1e-6), 0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks
           + (t3 - 2.0 * t2 + t) * (1.0 - ks)
           + (-2.0 * t3 + 3.0 * t2) * max_lum;
    }
    return clamp(e2 * span + src_min, 0.0, dst_max);
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(INV_SRGB_GAMMA)) - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(@location(0) uv_coord: vec2<f32>) -> @location(0) vec4<f32> {
    let y_raw = textureSample(tex_y, tex_sampler, uv_coord).r;
    let cbcr_raw = textureSample(tex_uv, tex_sampler, uv_coord).rg;
    let yuv = vec3<f32>(y_raw, cbcr_raw.x, cbcr_raw.y);

    let r_y = sample_lut_y(yuv.x);
    let r_cb = select(eval_mmr(u.mmr_cb_meta, u.mmr_cb_coefs, yuv), sample_lut_cb(yuv.y), u.mode_and_poly_flags.z > 0.5);
    let r_cr = select(eval_mmr(u.mmr_cr_meta, u.mmr_cr_coefs, yuv), sample_lut_cr(yuv.z), u.mode_and_poly_flags.w > 0.5);
    let reshaped = vec3<f32>(r_y, r_cb, r_cr);

    var lin2020: vec3<f32>;
    if (u.ycc_offset_and_cs.w > 1.5) {
        let shifted = reshaped - u.ycc_offset_and_cs.xyz;
        let lms_pq = vec3<f32>(
            dot(u.ycc_to_rgb_0.xyz, shifted),
            dot(u.ycc_to_rgb_1.xyz, shifted),
            dot(u.ycc_to_rgb_2.xyz, shifted),
        );
        let lms_lin = pq_eotf(lms_pq);
        lin2020 = max(vec3<f32>(
            dot(u.lms_to_bt2020_0.xyz, lms_lin),
            dot(u.lms_to_bt2020_1.xyz, lms_lin),
            dot(u.lms_to_bt2020_2.xyz, lms_lin),
        ), vec3<f32>(0.0));
    } else {
        let shifted = reshaped - vec3<f32>(0.0, 0.5, 0.5);
        let rgb_pq = vec3<f32>(
            shifted.x + 1.4746 * shifted.z,
            shifted.x - 0.1645531 * shifted.y - 0.5713531 * shifted.z,
            shifted.x + 1.8814 * shifted.y,
        );
        lin2020 = pq_eotf(rgb_pq);
    }

    if (u.mode_and_poly_flags.x > 1.5) {
        return vec4<f32>(lin2020, 1.0);
    }

    var mapped = lin2020;
    // Skip BT.2390 (saves 4 transcendental pow() ops/pixel) whenever scene peak fits display peak
    if (u.tone_params.y > u.tone_params.z) {
        let max_c = max(max(lin2020.r, lin2020.g), lin2020.b);
        if (max_c > 1e-7) {
            let e_in = pq_oetf_scalar(max_c);
            let span = max(u.tone_params.y - u.tone_params.x, 1e-5);
            let e_out = bt2390_eetf(e_in, u.tone_params.x, u.tone_params.w, span, u.tone_params.z);
            let y_out = pq_eotf_scalar(e_out);
            mapped = max(lin2020 * (y_out / max_c), vec3<f32>(0.0));
        } else {
            mapped = vec3<f32>(0.0);
        }
    }

    if (u.mode_and_poly_flags.x > 0.5) {
        return vec4<f32>(
            pq_oetf_scalar(mapped.r),
            pq_oetf_scalar(mapped.g),
            pq_oetf_scalar(mapped.b),
            1.0,
        );
    }

    // sdr_scale (10000.0 / max(peak_nits, 80.0)) is pre-folded into bt2020_to_bt709 on CPU
    let lin709 = vec3<f32>(
        dot(u.bt2020_to_bt709_0.xyz, mapped),
        dot(u.bt2020_to_bt709_1.xyz, mapped),
        dot(u.bt2020_to_bt709_2.xyz, mapped),
    );
    return vec4<f32>(linear_to_srgb(lin709), 1.0);
}
"#;

/// Number of `f32` elements in [`DoviGpuUniforms`] (`218 vec4<f32>` = `872` floats).
pub const DOVI_UNIFORM_FLOATS: usize = 872;
/// Byte size of [`DoviGpuUniforms`] (`872 * 4` = `3,488` bytes, std140 aligned).
pub const DOVI_UNIFORM_BYTES: usize = DOVI_UNIFORM_FLOATS * 4;

/// Packed fixed-size `f32` uniform payload matching `DoviUniforms` in `DOVI_RENDER_WGSL`.
///
/// Stored inline (`[f32; 872]`) so per-frame uniform packing requires zero heap allocations.
#[derive(Debug, Clone)]
pub struct DoviGpuUniforms {
    /// Flattened std140 float array ready for zero-copy `queue.write_buffer(...)`.
    pub floats: [f32; DOVI_UNIFORM_FLOATS],
}

impl DoviGpuUniforms {
    /// Build a GPU uniform buffer for one frame from `Reshaper` + `ColorParams` + `OutputTarget`
    /// with zero heap allocations.
    pub fn build(reshaper: &Reshaper, color: &ColorParams, target: OutputTarget) -> Self {
        let (mode_id, peak_nits) = match target {
            OutputTarget::SdrBt709 { peak_nits } => (0.0f32, peak_nits),
            OutputTarget::Hdr10Bt2020 { peak_nits } => (1.0f32, peak_nits),
            OutputTarget::LinearBt2020 => (2.0f32, 10_000.0),
        };
        let dst_max_pq = nits_to_pq(peak_nits) as f32;
        let sdr_scale = 10_000.0 / peak_nits.max(80.0);
        Self::build_precomputed(reshaper, color, mode_id, dst_max_pq, sdr_scale)
    }

    /// Zero-allocation builder accepting precomputed `(mode_id, dst_max_pq, sdr_scale)` to
    /// eliminate repeated `powf` evaluations when `OutputTarget` is unchanged across frames.
    pub fn build_precomputed(
        reshaper: &Reshaper,
        color: &ColorParams,
        mode_id: f32,
        dst_max_pq: f32,
        sdr_scale: f64,
    ) -> Self {
        let mut f = [0.0f32; DOVI_UNIFORM_FLOATS];
        let mut idx = 0usize;

        let mut push_mat3 = |m: [[f64; 3]; 3], scale: f64| {
            for row in m {
                f[idx] = (row[0] * scale) as f32;
                f[idx + 1] = (row[1] * scale) as f32;
                f[idx + 2] = (row[2] * scale) as f32;
                f[idx + 3] = 0.0;
                idx += 4;
            }
        };

        push_mat3(color.ycc_to_rgb, 1.0);
        push_mat3(color.lms_to_bt2020, 1.0);
        // Pre-fold SDR luminance scale into BT.2020->BT.709 matrix to save a per-pixel vec3 mul
        push_mat3(BT2020_TO_BT709, sdr_scale);

        f[idx] = color.ycc_offset[0] as f32;
        f[idx + 1] = color.ycc_offset[1] as f32;
        f[idx + 2] = color.ycc_offset[2] as f32;
        f[idx + 3] = color.signal_color_space as f32;
        idx += 4;

        let span = (color.scene_max_pq - color.scene_min_pq).max(1e-5);
        f[idx] = color.scene_min_pq as f32;
        f[idx + 1] = color.scene_max_pq as f32;
        f[idx + 2] = dst_max_pq;
        f[idx + 3] = (1.0 / span) as f32;
        idx += 4;

        f[idx] = mode_id;
        f[idx + 1] = if reshaper.is_poly_only[0] { 1.0 } else { 0.0 };
        f[idx + 2] = if reshaper.is_poly_only[1] { 1.0 } else { 0.0 };
        f[idx + 3] = if reshaper.is_poly_only[2] { 1.0 } else { 0.0 };
        idx += 4;

        // 3 x 256 LUT floats (memcpy)
        for lut in &reshaper.poly_luts {
            f[idx..idx + 256].copy_from_slice(lut);
            idx += 256;
        }

        // Pack first MMR segment for Cb (1) and Cr (2)
        for cmp in [1usize, 2usize] {
            let mmr = reshaper.mapping().components[cmp]
                .curves()
                .iter()
                .find_map(|c| match c {
                    MappingCurve::Mmr {
                        order, constant, ..
                    } => Some((*order, *constant, c.mmr_coeffs())),
                    _ => None,
                });
            if let Some((order, constant, coeffs)) = mmr {
                f[idx] = constant as f32;
                f[idx + 1] = order as f32;
                idx += 4;
                for o in 0..3 {
                    if let Some(row) = coeffs.get(o) {
                        for k in 0..7 {
                            f[idx + k] = row[k] as f32;
                        }
                    }
                    idx += 8;
                }
            } else {
                idx += 28;
            }
        }
        debug_assert_eq!(idx, DOVI_UNIFORM_FLOATS);

        Self { floats: f }
    }

    /// Build a diagnostic pass-through uniform buffer that skips Dolby Vision Profile 5
    /// reshaping and IPTPQc2 conversion (treats input as standard BT.2020 YCbCr PQ).
    /// Useful for visual A/B verification against un-reshaped Profile 5 playback.
    pub fn raw_ycbcr_bypass(target: OutputTarget) -> Self {
        let mut f = [0.0f32; DOVI_UNIFORM_FLOATS];
        let mut idx = 0usize;
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (mode_id, peak_nits) = match target {
            OutputTarget::SdrBt709 { peak_nits } => (0.0f32, peak_nits),
            OutputTarget::Hdr10Bt2020 { peak_nits } => (1.0f32, peak_nits),
            OutputTarget::LinearBt2020 => (2.0f32, 10_000.0),
        };
        let sdr_scale = 10_000.0 / peak_nits.max(80.0);
        let mut push_mat3 = |m: [[f64; 3]; 3], scale: f64| {
            for row in m {
                f[idx] = (row[0] * scale) as f32;
                f[idx + 1] = (row[1] * scale) as f32;
                f[idx + 2] = (row[2] * scale) as f32;
                idx += 4;
            }
        };
        push_mat3(identity, 1.0);
        push_mat3(identity, 1.0);
        push_mat3(BT2020_TO_BT709, sdr_scale);

        f[idx + 1] = 0.5;
        f[idx + 2] = 0.5;
        idx += 4;

        let src_max_pq = nits_to_pq(1000.0);
        let dst_max_pq = nits_to_pq(peak_nits);
        f[idx + 1] = src_max_pq as f32;
        f[idx + 2] = dst_max_pq as f32;
        f[idx + 3] = (1.0 / src_max_pq.max(1e-5)) as f32;
        idx += 4;

        f[idx] = mode_id;
        f[idx + 1] = 1.0;
        f[idx + 2] = 1.0;
        f[idx + 3] = 1.0;
        idx += 4;

        for _ in 0..3 {
            for i in 0..256 {
                f[idx + i] = i as f32 * (1.0 / 255.0);
            }
            idx += 256;
        }
        Self { floats: f }
    }

    /// Write little-endian bytes directly into a caller-provided stack/reusable array (zero allocation).
    pub fn write_le_bytes_into(&self, out: &mut [u8; DOVI_UNIFORM_BYTES]) {
        for (i, &v) in self.floats.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    /// Serialize to a fixed-size little-endian byte array (zero heap allocation).
    pub fn to_le_bytes_array(&self) -> [u8; DOVI_UNIFORM_BYTES] {
        let mut out = [0u8; DOVI_UNIFORM_BYTES];
        self.write_le_bytes_into(&mut out);
        out
    }

    /// Serialize to little-endian byte vector for `wgpu::Queue::write_buffer` (100% safe Rust).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        self.to_le_bytes_array().to_vec()
    }
}
