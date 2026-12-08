<div align="center">

# baka-dovi

**Dolby Vision RPU parsing, Profile 5/8 reshaping, BT.2390 tone mapping, and WGSL GPU rendering in pure Rust.**

[![Rust](https://img.shields.io/badge/Rust-2024-DEA584?logo=rust&logoColor=white)](Cargo.toml)
[![Unsafe](https://img.shields.io/badge/unsafe-forbid-2EA043)](crates/baka-dovi-core/src/lib.rs)
[![Dependencies](https://img.shields.io/badge/dependencies-0-0969DA)](Cargo.toml)
[![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue)](LICENSE)

**English** · [简体中文](README.zh-CN.md)

[Quick start](#quick-start) · [Architecture](#architecture) · [Rust API](#rust-api) · [Output modes](#output-modes) · [Integration](#integration) · [Benchmarks](#benchmarks)

</div>

`baka-dovi` provides a zero-dependency, `#![forbid(unsafe_code)]` Rust library and CLI for parsing Dolby Vision MP4/HEVC bitstreams, verifying `NAL_UNSPEC62` RPU frames, evaluating Profile 5 (`IPTPQc2`) and Profile 8 reshaping curves, and driving real-time `wgpu` (Direct3D 12 / Metal / Vulkan) GPU rendering without `libmpv`, `libplacebo`, or any C/FFI dependency.

Requires Rust **1.100.0**, pinned in `rust-toolchain.toml`.

## Quick start

```sh
cargo install --path crates/baka-dovi-cli --locked

# Inspect MP4 boxes, dvcC/dvvC profile, companion audio, and first RPU
baka-dovi inspect input.mp4

# Parse and MPEG-2 CRC-32 verify RPU frames across the stream
baka-dovi rpu input.mp4 20

# Extract raw Annex-B NAL_UNSPEC62 RPU stream
baka-dovi extract-rpu input.mp4 output.rpu.bin

# Evaluate Profile 5 IPTPQc2 reshaping + BT.2390 tone mapping on sample pixels
baka-dovi eval input.mp4 sdr
baka-dovi eval input.mp4 hdr10

# Inspect GPU adapter & OS native hardware HEVC 10-bit decoder
baka-dovi gpu-info

# End-to-end hardware HEVC 10-bit decode + GPU WGSL Dolby Vision render to PNG
baka-dovi render input.mp4 frame80_sdr.png 80 sdr
baka-dovi render input.mp4 frame80_raw.png 80 raw

# Emit the production wgpu WGSL fragment shader
baka-dovi shader-dump dovi_render.wgsl

# Benchmark per-frame RPU parsing + 1D LUT generation + std140 GPU uniform packing
baka-dovi bench input.mp4 200

# Benchmark OS hardware HEVC 10-bit P010 decode + live wgpu GPU render throughput
baka-dovi bench-gpu input.mp4 200
```

MP4 inputs may be complete local files or fast-start progressive prefixes (for example, an HTTP `Range` head buffer). The container parser gracefully indexes all samples from `moov` and operates on every resident sample inside the buffer.

## Architecture

```text
  MP4 / fMP4 / Annex-B HEVC Stream
         │
         ├──► baka-dovi-container (dvh1/dvhe/hvcC/dvcC/dvvC + sample table demuxer)
         │          │
         │          ▼
         ├──► OS Hardware HEVC 10-bit Decoder (Media Foundation / VideoToolbox / VA-API)
         │          │  P010 GPU Texture (R16Unorm Y + Rg16Unorm UV)
         │          │
         └──► baka-dovi-core (NAL_UNSPEC62 -> RBSP -> MPEG-2 CRC-32 -> RPU + DM v1/v2.x)
                    │  256-entry Poly LUTs + 3D MMR + IPTPQc2/HPE LMS + L1 BT.2390
                    │  std140 Uniform Payload (872 f32 / 3,488 bytes per frame)
                    ▼
              DOVI_RENDER_WGSL (wgpu fragment shader -> SDR BT.709 / HDR10 BT.2020 / Linear)
```

| Crate | Purpose | Dependencies | Safety |
| --- | --- | --- | --- |
| `baka-dovi-core` | RPU bitstream parser, CRC-32, Poly/MMR reshaper, IPTPQc2/PQ/BT.2390 color math, `DOVI_RENDER_WGSL` & std140 uniform packer | 0 | `#![forbid(unsafe_code)]` |
| `baka-dovi-container` | Pure-Rust MP4/fMP4 Dolby Vision demuxer (`dvh1`/`dvhe`/`hev1`/`hvc1`, `dvcC`/`dvvC`, `hvcC`, companion audio) | `baka-dovi-core` | `#![forbid(unsafe_code)]` |
| `baka-dovi-gpu` | Cross-platform `wgpu` (DX12 / Metal / Vulkan) GPU P010 renderer (`R16Unorm`+`Rg16Unorm`, automatic `R16Float` fallback) | `wgpu`, `pollster` | `#![forbid(unsafe_code)]` |
| `baka-dovi-hwdec` | Cross-platform OS-native hardware HEVC 10-bit P010 decoder (Windows Media Foundation D3D11VA, macOS VideoToolbox, Linux VA-API/GStreamer) | OS-native only | platform FFI isolated |
| `baka-dovi-cli` | Diagnostic, RPU extraction, GPU/hwdec probe, end-to-end hardware decode + GPU PNG render, shader dump, and benchmarking CLI | workspace | `#![forbid(unsafe_code)]` |

## Rust API

```toml
[dependencies]
baka-dovi-core = { path = "crates/baka-dovi-core" }
baka-dovi-container = { path = "crates/baka-dovi-container" }
```

```rust
use baka_dovi_container::DoviTrack;
use baka_dovi_core::{DOVI_RENDER_WGSL, DoviPipeline, OutputTarget, Result};

pub fn prepare_frame_uniforms(mp4_bytes: &[u8]) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    let track = DoviTrack::parse(mp4_bytes)?;
    let mut pipeline = DoviPipeline::new();

    for sample in track.samples.iter().take(track.resident_sample_count(mp4_bytes)) {
        for raw_rpu in track.extract_sample_rpus(mp4_bytes, sample) {
            let rpu = pipeline.push_rpu_nalu(raw_rpu)?;
            assert!(rpu.crc32_verified);

            // Pack 3,488-byte std140 uniform payload for wgpu::Queue::write_buffer
            let uniforms = pipeline
                .build_gpu_uniforms(OutputTarget::SdrBt709 { peak_nits: 203.0 })
                .expect("active frame metadata");
            let gpu_bytes = uniforms.to_le_bytes();
            let _wgsl = DOVI_RENDER_WGSL;
            return Ok(gpu_bytes);
        }
    }
    Ok(Vec::new())
}
```

`DoviPipeline` maintains per-stream state for `use_prev_vdr_rpu_flag` frame reuse. Call `pipeline.reset()` on seeks or track switches.

## Output modes

| Output target | Rust configuration | Color space & transfer | Use case |
| --- | --- | --- | --- |
| SDR display | `OutputTarget::SdrBt709 { peak_nits: 203.0 }` | BT.709 primaries + sRGB OETF + dynamic L1 BT.2390 EETF | Standard desktop monitors and laptops |
| HDR10 display | `OutputTarget::Hdr10Bt2020 { peak_nits: 1000.0 }` | BT.2020 primaries + SMPTE ST 2084 PQ OETF + BT.2390 EETF | Windows HDR / macOS EDR / HDR TVs |
| Scene-referred linear | `OutputTarget::LinearBt2020` | Linear BT.2020 RGB (`1.0 == 10,000 nits`) | Custom compositors and downstream grading |

### Supported scope

- **Containers & streams**: MP4/fMP4 (`dvh1`, `dvhe`, `hev1`, `hvc1`), `dvcC`/`dvvC` configuration records, `hvcC` length-prefixed samples, and Annex-B HEVC `NAL_UNSPEC62` streams.
- **RPU syntax**: RBSP emulation-prevention unescaping, MPEG-2 CRC-32 validation, `rpu_data_header`, `vdr_rpu_data_mapping` (1D piecewise Polynomial orders 1–2 + 3D MMR orders 1–3), `vdr_rpu_data_nlq` (Profile 7 linear deadzone parameters), and `vdr_dm_data` for both DM v1 and CM v4.0 / DM v2.x (`L1`, `L2`, `L4`, `L5`, `L6`, `L9`, `L11`, `L254`).
- **Color & tone mapping**: Full Profile 5 `IPTPQc2` decode (`ycc_to_rgb` inverse IPT + ST 2084 PQ EOTF + RPU inverse cross-talk `rgb_to_lms` + BT.2020 Hunt-Pointer-Estevez `LMS -> RGB`), Profile 8.1/7 BT.2020 YCbCr PQ decode, and ITU-R BT.2390 Hermite spline tone mapping driven by per-frame Level 1 metadata.
- **GPU shader**: Complete zero-copy `DOVI_RENDER_WGSL` fragment shader for 10-bit P010 (`R16Unorm` + `Rg16Unorm`) textures.

**Non-goals / boundaries**: `baka-dovi` delegates HEVC slice decoding to OS-native hardware decoders via `baka-dovi-hwdec` (Windows Media Foundation D3D11VA, macOS VideoToolbox, Linux VA-API/GStreamer) rather than bundling a software HEVC decoder, does not composite dual-layer Profile 7 FEL enhancement surfaces onto base-layer textures, and does not apply Dolby proprietary L2/L8 creative trim curves beyond standard L1 BT.2390 tone mapping.

## Integration

The host player owns media transport, demuxing (or uses `baka-dovi-container`), OS hardware HEVC decoding, audio playback, and swapchain presentation. For each decoded video frame:

1. Extract `NAL_UNSPEC62` from the compressed HEVC access unit (`extract_rpu_nalus_from_hvcc_sample` or `extract_rpu_nalus_from_annexb`).
2. Feed the RPU into `DoviPipeline::push_rpu_nalu`.
3. Upload `pipeline.build_gpu_uniforms(target).to_le_bytes()` (3,488 bytes) to a `wgpu` uniform buffer (`@group(0) @binding(0)`).
4. Bind the hardware-decoded P010 `Y` (`@binding(1)`) and `UV` (`@binding(2)`) planes and render a full-screen triangle with `DOVI_RENDER_WGSL`.

See [DESIGN.md](DESIGN.md), [core API guide](crates/baka-dovi-core/README.md), and [CLI guide](crates/baka-dovi-cli/README.md).

## Benchmarks

Verified against a real production **Dolby Vision Profile 5 (`dvh1.05.04`, 1920×1080 @ 25 fps, CM v4.0 / DM v2.x, 13 extension blocks)** music video stream (`mp4a` companion audio):

| Metric | Measured result |
| --- | --- |
| Resident RPU frames verified (MPEG-2 CRC-32) | 97 / 97 (100%) |
| Profile 5 neutral-grey achromatic deviation (`|R - G|`, `|G - B|`) | `< 1e-4` (linear BT.2020), `< 1e-3` (SDR BT.709), `< 0.015` GPU vs CPU |
| CPU metadata throughput — full metadata (`push_rpu_nalu` + Slicing-by-8 CRC-32) | **1.88 µs/frame** (**531,871 frames/sec**, single thread, `--release`) |
| CPU metadata throughput — zero-alloc playback hot path (`ingest_rpu_nalu_fast`) | **1.05 µs/frame** (**949,096 frames/sec**, 0 heap allocs/frame) |
| OS hardware HEVC 10-bit decode (Windows D3D11VA P010, pooled, 1920×1080) | **1.79 ms/frame** (**557.1 fps**) |
| Live GPU render throughput (RTX 4080 DX12, zero-copy `R16Unorm+Rg16Unorm` P010) | **0.385 ms/frame** (**2,597.2 fps** upload+draw; **0.065 ms / 15,459 fps** zero-PCIe-copy shader; **1.07 ms / 936.7 fps** mapped RGBA8 readback) |
| External crate dependencies in `baka-dovi-core` & `baka-dovi-container` | **0** |

## Development

```sh
cargo build --release --locked
cargo test --release --locked
cargo clippy --release --all-targets --locked -- -D warnings
cargo fmt --check
```

Use release builds for playback integration and performance measurements.

## License

[GPL-3.0-or-later](LICENSE). See [NOTICE](NOTICE) for specification references and notices.
