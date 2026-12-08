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

# Probe wgpu GPU adapter & OS-native hardware HEVC 10-bit decoder
baka-dovi gpu-info

# Hardware-decode HEVC 10-bit P010 + GPU WGSL render frame #n to lossless PNG
baka-dovi render <input.mp4> <output.png> [frame_index] [sdr|hdr10|raw]

# Export the production wgpu WGSL Dolby Vision fragment shader
baka-dovi shader-dump [output.wgsl]

# Benchmark RPU parse + LUT build + std140 GPU uniform packing
baka-dovi bench <input.mp4> [iterations]

# Benchmark OS hardware HEVC 10-bit P010 decode + live wgpu GPU render throughput
baka-dovi bench-gpu <input.mp4> [iterations]
```
