# baka-dovi-core

Zero-dependency, `#![forbid(unsafe_code)]` Rust core for Dolby Vision RPU parsing, Profile 5/8 reshaping, ITU-R BT.2390 tone mapping, and `wgpu` WGSL GPU uniform packing.

## Modules

- `bitreader`: Big-endian bitstream reader with Exp-Golomb (`ue`/`se`) and RBSP emulation-prevention unescaping.
- `crc32`: Unreflected MPEG-2 CRC-32 (`0x04C11DB7`) for RPU integrity verification.
- `config`: `dvcC` / `dvvC` ISO BMFF configuration box parser (`DoviConfigRecord`).
- `nalu`: HEVC `hvcC` length-prefixed and Annex-B `NAL_UNSPEC62` RPU extractor.
- `rpu`: Full RPU parser (`RpuDataHeader`, `RpuDataMapping`, `RpuDataNlq`, `VdrDmData` DM v1 + CM v4.0 / DM v2.x).
- `reshape`: Piecewise 1D Polynomial (orders 1–2) + 3D MMR (orders 1–3) reshaper with precomputed 256-entry 1D LUTs.
- `color`: Profile 5 `IPTPQc2 -> LMS -> HPE BT.2020 -> BT.709`, ST 2084 PQ EOTF/OETF, and dynamic L1 ITU-R BT.2390 tone mapping.
- `gpu`: `DoviGpuUniforms` std140 packer (872 `f32` / 3,488 bytes) and `DOVI_RENDER_WGSL` production fragment shader.

## Example

```rust
use baka_dovi_core::{DoviPipeline, OutputTarget};

fn process_rpu(raw_nalu: &[u8]) -> baka_dovi_core::Result<Vec<u8>> {
    let mut pipeline = DoviPipeline::new();
    let rpu = pipeline.push_rpu_nalu(raw_nalu)?;
    assert!(rpu.crc32_verified);
    let uniforms = pipeline
        .build_gpu_uniforms(OutputTarget::SdrBt709 { peak_nits: 203.0 })
        .unwrap();
    Ok(uniforms.to_le_bytes())
}
```
