# baka-dovi Design Specification

## 1. Goals & Architectural Boundary

`baka-dovi` implements the complete Dolby Vision metadata, reshaping, color-conversion, and dynamic tone-mapping layer in 100% safe, zero-dependency Rust (`#![forbid(unsafe_code)]`), so desktop and cross-platform media players (including BakaMusic) can play Dolby Vision streams natively via OS hardware HEVC decoders + `wgpu` without bundling `libmpv` or `libplacebo`.

### Layer Separation

| Layer | Owner | Format / Interface |
| --- | --- | --- |
| Container Demuxing | `baka-dovi-container` (or host demuxer) | MP4/fMP4 (`dvh1`, `dvhe`, `hvcC`, `dvcC`/`dvvC`, `stbl`) |
| HEVC 10-bit Video Decode | OS Hardware Decoder (MFT / VideoToolbox / VA-API) | Zero-copy P010 GPU surface (`R16Unorm` Y + `Rg16Unorm` UV) |
| RPU Parsing & Color Pipeline | `baka-dovi-core` | `NAL_UNSPEC62` -> `DoviRpu` -> `Reshaper` + `ColorParams` -> 3,488-byte std140 uniform |
| Frame Presentation | Host `wgpu` Render Pass | `DOVI_RENDER_WGSL` fragment shader -> SDR BT.709 / HDR10 BT.2020 |

## 2. Bitstream & RPU Parsing

### 2.1 NAL Extraction & RBSP De-Emulation
- HEVC `NAL_UNSPEC62` (`nal_unit_type == 62`, header bytes `0x7c 0x01`) carries a leading `0x19` prefix byte followed by the RBSP payload, a 32-bit big-endian **MPEG-2 CRC-32** (`poly = 0x04C11DB7`, `init = 0xFFFFFFFF`, unreflected, no final XOR), and a trailing `0x80` stop byte (plus optional trailing zero padding).
- Emulation prevention sequences (`00 00 03`) are stripped before CRC-32 verification and bit-level decoding.

### 2.2 `rpu_data_header` & `vdr_rpu_data_mapping`
- Parses fixed-point (`coefficient_data_type == 0`, signed integer `se(v)` + `coefficient_log2_denom` fractional bits) and IEEE-754 float (`coefficient_data_type == 1`) reshaping coefficients.
- Pivots are delta-coded in `bl_bit_depth` (typically 10-bit) and normalized by `1 / 2^bl_bit_depth` (`1 / 1024.0`), matching P010 `R16Unorm` hardware texture normalization.
- Supports up to 8 piecewise segments per component:
  - **1D Polynomial (`mapping_idc == 0`)**: orders 1–2 (including `linear_interp_flag`).
  - **3D MMR (`mapping_idc == 1`)**: orders 1–3 with 7 cross-channel basis terms per order over `(Y, Cb, Cr)`:
    $$m_k(y, u, v) = [y^k, u^k, v^k, (yu)^k, (yv)^k, (uv)^k, (yuv)^k]$$

### 2.3 `vdr_dm_data` (DM v1 + CM v4.0 / DM v2.x)
- Parses `ycc_to_rgb_coef` (`Q2.13`, scale `1/8192`), `ycc_to_rgb_offset` (`Q4.28`, scale `1/2^28`), `rgb_to_lms_coef` (`Q2.14`, scale `1/16384`), signal EOTF/color-space/range fields, and source mastering PQ bounds.
- Parses both DM v1 and optional CM v4.0 (DM v2.x) extension block groups with byte alignment after each `num_ext_blocks` Exp-Golomb count, decoding Levels `1`, `2`, `4`, `5`, `6`, `9`, `11`, and `254` while safely skipping unknown extension levels by exact byte length.

## 3. Profile 5 (`IPTPQc2`) Color Pipeline

Profile 5 encodes non-HDR10-compatible `IPTPQc2` signals (`signal_color_space == 2`). Rendering Profile 5 through a standard YCbCr BT.2020 matrix produces severe green/magenta distortion. `baka-dovi-core` implements the exact inverse transform:

1. **Inverse Reshaping**: Map 10-bit base-layer `(Y, Cb, Cr)` through per-channel Poly/MMR curves to reshaped `(I, P, T)` in `[0, 1]`.
2. **Offset & Inverse IPT Matrix**:
   $$\text{LMS}_{\text{ct,PQ}} = M_{\text{ycc\_to\_rgb}} \cdot (\text{IPT} - o_{\text{ycc}})$$
   where $o_{\text{ycc}} = [0, 0.5, 0.5]^T$ and $M_{\text{ycc\_to\_rgb}} \approx M_{\text{IPT}}^{-1}$.
3. **SMPTE ST 2084 PQ EOTF**:
   $$\text{LMS}_{\text{ct,lin}} = \text{EOTF}_{\text{PQ}}(\text{LMS}_{\text{ct,PQ}})$$
4. **Inverse Cross-Talk + HPE BT.2020 LMS -> Linear RGB**:
   In Profile 5, the RPU's `rgb_to_lms` matrix carries the inverse 2% cross-talk matrix $M_{\text{ct}}^{-1}$ (diagonal `1.0425`, off-diagonal `-0.0213`). `ColorParams::from_dm` pre-multiplies it once per frame with the BT.2020-referred Hunt-Pointer-Estevez `LMS -> RGB` matrix:
   $$M_{\text{lms\_to\_bt2020}} = M_{\text{HPE,BT2020}}^{-1} \cdot M_{\text{rgb\_to\_lms}}$$
   $$\text{RGB}_{\text{2020,lin}} = \max(M_{\text{lms\_to\_bt2020}} \cdot \text{LMS}_{\text{ct,lin}},\ 0)$$

## 4. Dynamic Tone Mapping (ITU-R BT.2390)

Per-frame Level 1 (`min_pq`, `max_pq`, `avg_pq`) drives luminance-preserving max-RGB Hermite spline roll-off in the PQ domain from `[scene_min_pq, scene_max_pq]` to `[0, dst_max_pq]`:
- Knee start: $K_S = 1.5 \cdot \text{maxLum} - 0.5$
- Smooth cubic Hermite compression for $E_1 \ge K_S$, preserving mid-tones and avoiding hard highlight clipping.
- For SDR targets (`OutputTarget::SdrBt709`), linear BT.2020 is scaled by `10000 / peak_nits`, converted to BT.709 via `BT2020_TO_BT709`, and encoded with the sRGB OETF.

## 5. GPU Uniform Layout (`std140`)

`DoviGpuUniforms` packs exactly **218 `vec4<f32>`** slots (**872 floats / 3,488 bytes**) matching `struct DoviUniforms` in `DOVI_RENDER_WGSL`:

| Offset (vec4) | Count | Field |
| --- | --- | --- |
| `0..3` | 3 | `ycc_to_rgb` 3×3 matrix (rows padded to `vec4`) |
| `3..6` | 3 | `lms_to_bt2020` pre-multiplied 3×3 matrix |
| `6..9` | 3 | `bt2020_to_bt709` 3×3 matrix |
| `9` | 1 | `ycc_offset.xyz` + `signal_color_space` |
| `10` | 1 | `scene_min_pq`, `scene_max_pq`, `dst_max_pq`, `target_peak_nits` |
| `11` | 1 | `output_mode`, `is_poly_only[0..3]` |
| `12..204` | 192 | 3 × 256-entry precomputed 1D Poly LUTs (`64 vec4` per channel) |
| `204..218` | 14 | 3D MMR fallback metadata & 3×7 coefficients for `Cb` and `Cr` |
