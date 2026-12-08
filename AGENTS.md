# Repository Guidelines

## Scope & Standards

`baka-dovi` is a standalone, pure-Rust Dolby Vision RPU parser, Profile 5/8 reshaping engine, BT.2390 dynamic tone mapper, MP4/fMP4 Dolby Vision demuxer, and `wgpu`/WGSL rendering toolkit.

- Toolchain: Rust `1.100.0` (pinned in `rust-toolchain.toml`), edition `2024`.
- License: `GPL-3.0-or-later`.
- Zero external crate dependencies across the entire workspace; `#![forbid(unsafe_code)]` is enforced on every crate.

## Layout

```text
crates/
  baka-dovi-core/       RPU bitstream parser, CRC-32, Poly/MMR reshaper, IPTPQc2/BT.2390 math, WGSL shader
  baka-dovi-container/  MP4/fMP4 Dolby Vision track & NAL_UNSPEC62 sample extractor
  baka-dovi-cli/        CLI (`inspect`, `rpu`, `extract-rpu`, `eval`, `shader-dump`, `bench`)
```

## Rules

- Keep every crate dependency-free and `#![forbid(unsafe_code)]`.
- Never commit media samples placed under `.local/` or build artifacts under `target/`.
- Verify any bitstream or color-science change with unit tests and real sample validation before committing.

## Verification

```sh
cargo fmt --check
cargo test --release --locked
cargo clippy --release --all-targets --locked -- -D warnings
```
