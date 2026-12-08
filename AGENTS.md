# Repository Guidelines

## Scope & Standards

`baka-dovi` is a standalone, pure-Rust Dolby Vision RPU parser, Profile 5/8 reshaping engine, BT.2390 dynamic tone mapper, MP4/fMP4 Dolby Vision demuxer, and `wgpu`/WGSL rendering toolkit.

- Toolchain: Rust `1.100.0` (pinned in `rust-toolchain.toml`), edition `2024`.
- License: `GPL-3.0-or-later`.
- Core crates (`baka-dovi-core`, `baka-dovi-container`) have zero third-party dependencies and enforce `#![forbid(unsafe_code)]`; `baka-dovi-gpu` and `baka-dovi-cli` enforce `#![forbid(unsafe_code)]`; `baka-dovi-hwdec` isolates OS-native hardware decoder FFI per platform (`windows_mf`, `macos_vt`, `linux_vaapi`).

## Layout

```text
crates/
  baka-dovi-core/       RPU bitstream parser, CRC-32, Poly/MMR reshaper, IPTPQc2/BT.2390 math, WGSL shader
  baka-dovi-container/  MP4/fMP4 Dolby Vision track & NAL_UNSPEC62 sample extractor
  baka-dovi-gpu/        Cross-platform wgpu (DX12 / Metal / Vulkan) P010 GPU renderer
  baka-dovi-hwdec/      Cross-platform OS-native hardware HEVC 10-bit P010 decoder
  baka-dovi-cli/        CLI (`inspect`, `rpu`, `extract-rpu`, `eval`, `gpu-info`, `render`, `shader-dump`, `bench`)
```

## Rules

- Keep `baka-dovi-core` and `baka-dovi-container` dependency-free and `#![forbid(unsafe_code)]`; keep `baka-dovi-gpu` and `baka-dovi-cli` `#![forbid(unsafe_code)]`.
- Never commit media samples placed under `.local/` or build artifacts under `target/`.
- Verify any bitstream or color-science change with unit tests and real sample validation before committing.

## Verification

```sh
cargo fmt --check
cargo test --release --locked
cargo clippy --release --all-targets --locked -- -D warnings
```
