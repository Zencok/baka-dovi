# baka-dovi-cli

Command-line utility for inspecting Dolby Vision MP4/fMP4 containers, verifying `NAL_UNSPEC62` RPU frames, extracting raw RPU bitstreams, exporting the `wgpu` WGSL shader, and benchmarking per-frame CPU overhead.

## Commands

```sh
# Container + dvcC/dvvC + first RPU summary
baka-dovi inspect <input.mp4>

# Parse & MPEG-2 CRC-32 verify resident RPU frames (optional frame limit)
baka-dovi rpu <input.mp4> [limit]

# Extract raw Annex-B NAL_UNSPEC62 stream
baka-dovi extract-rpu <input.mp4> <output.rpu.bin>

# Evaluate Profile 5/8 reshaping & BT.2390 color on test pixels (sdr | hdr10 | linear)
baka-dovi eval <input.mp4> [sdr|hdr10|linear]

# Export the production wgpu WGSL Dolby Vision fragment shader
baka-dovi shader-dump [output.wgsl]

# Benchmark RPU parse + LUT build + std140 GPU uniform packing
baka-dovi bench <input.mp4> [iterations]
```
