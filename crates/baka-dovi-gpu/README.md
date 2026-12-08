# baka-dovi-gpu

Cross-platform `wgpu` (Direct3D 12 / Metal / Vulkan) GPU renderer for Dolby Vision 10-bit P010 frames, executing `DOVI_RENDER_WGSL` directly on the GPU.

- `#![forbid(unsafe_code)]`
- Native `R16Unorm` + `Rg16Unorm` P010 sampling when `TEXTURE_FORMAT_16BIT_NORM` is available, with automatic `R16Float` + `Rg16Float` fallback on minimal/software adapters.
- Supports both live swapchain rendering (`render_into_view`) and offscreen readback (`render_to_rgba8`).
