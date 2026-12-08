# baka-dovi-hwdec

Cross-platform OS-native hardware HEVC 10-bit (`P010`) video decoder for Dolby Vision base layers, with zero FFmpeg or libmpv dependency:

| Platform | Native Backend | Output Format |
| --- | --- | --- |
| Windows | Media Foundation (`IMFTransform` HEVC) + Direct3D 11 (`IMFDXGIDeviceManager` / D3D11VA) | `MFVideoFormat_P010` (fallback `NV12`) |
| macOS | Apple `VideoToolbox` (`VTDecompressionSession`) + `CoreMedia` / `CoreVideo` (`IOSurface`) | `420YpCbCr10BiPlanarFullRange` / `VideoRange` (`P010`) |
| Linux | Runtime-loaded GStreamer VA-API / NVDEC / Vulkan Video (`vah265dec` / `vaapih265dec` / `nvh265dec`) + `/dev/dri/renderD*` libva probe | `P010_10LE` |
