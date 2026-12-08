<div align="center">

# baka-dovi

**纯 Rust 实现的杜比视界 RPU 解析、Profile 5/8 重塑、BT.2390 色调映射与 WGSL GPU 渲染管线。**

[![Rust](https://img.shields.io/badge/Rust-2024-DEA584?logo=rust&logoColor=white)](Cargo.toml)
[![Unsafe](https://img.shields.io/badge/unsafe-forbid-2EA043)](crates/baka-dovi-core/src/lib.rs)
[![Dependencies](https://img.shields.io/badge/dependencies-0-0969DA)](Cargo.toml)
[![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue)](LICENSE)

[English](README.md) · **简体中文**

[快速开始](#快速开始) · [架构总览](#架构总览) · [Rust API](#rust-api) · [输出模式](#输出模式) · [播放器集成](#播放器集成) · [实测基准](#实测基准)

</div>

`baka-dovi` 提供零第三方依赖、`#![forbid(unsafe_code)]` 的纯 Rust 核心库与命令行工具，用于解析杜比视界 MP4/HEVC 码流、校验 `NAL_UNSPEC62` RPU 元数据帧、执行 Profile 5（`IPTPQc2`）与 Profile 8 重塑曲线，并直接驱动 `wgpu`（Direct3D 12 / Metal / Vulkan）实时 GPU 渲染，彻底摆脱对 `libmpv`、`libplacebo` 及任意 C/FFI 库的依赖。

需要 Rust **1.100.0**，仓库通过 `rust-toolchain.toml` 固定工具链。

## 快速开始

```sh
cargo install --path crates/baka-dovi-cli --locked

# 检查 MP4 容器结构、dvcC/dvvC 配置、伴随音轨与首帧 RPU 元数据
baka-dovi inspect input.mp4

# 逐帧解析并对码流中的 RPU 执行 MPEG-2 CRC-32 校验
baka-dovi rpu input.mp4 20

# 提取原始 Annex-B 格式 NAL_UNSPEC62 RPU 比特流
baka-dovi extract-rpu input.mp4 output.rpu.bin

# 在样本像素上验证 Profile 5 IPTPQc2 重塑与 BT.2390 动态色调映射
baka-dovi eval input.mp4 sdr
baka-dovi eval input.mp4 hdr10

# 探测本机 wgpu GPU 适配器与操作系统原生 HEVC 10-bit 硬解能力
baka-dovi gpu-info

# 端到端硬件 HEVC 10-bit 解码 + GPU WGSL 杜比视界渲染导出 PNG
baka-dovi render input.mp4 frame80_sdr.png 80 sdr
baka-dovi render input.mp4 frame80_raw.png 80 raw

# 导出生产级 wgpu WGSL 杜比视界片段着色器
baka-dovi shader-dump dovi_render.wgsl

# 压测单帧 RPU 解析 + 1D LUT 构建 + std140 GPU Uniform 打包性能
baka-dovi bench input.mp4 200

# 压测系统原生 HEVC 10-bit P010 硬解 + 实机 wgpu GPU 渲染吞吐
baka-dovi bench-gpu input.mp4 200
```

MP4 输入既支持完整的本地文件，也支持带 fast-start `moov` 的分段前缀缓冲（例如 HTTP `Range` 头部拉取数据）。容器解析器会建立完整样本索引并自动对当前缓冲区内所有驻留帧执行解析。

## 架构总览

```text
  MP4 / fMP4 / Annex-B HEVC 码流
         │
         ├──► baka-dovi-container（dvh1/dvhe/hvcC/dvcC/dvvC 与样本表解封装）
         │          │
         │          ▼
         ├──► 操作系统硬件 HEVC 10-bit 解码器（Media Foundation / VideoToolbox / VA-API）
         │          │  P010 GPU 纹理（R16Unorm Y + Rg16Unorm UV）
         │          │
         └──► baka-dovi-core（NAL_UNSPEC62 -> RBSP 脱壳 -> MPEG-2 CRC-32 -> RPU + DM v1/v2.x）
                    │  256 项 Poly LUT + 3D MMR + IPTPQc2/HPE LMS + L1 BT.2390
                    │  std140 Uniform 载荷（每帧 872 个 f32 / 3,488 字节）
                    ▼
              DOVI_RENDER_WGSL（wgpu 片段着色器 -> SDR BT.709 / HDR10 BT.2020 / Linear）
```

| Crate | 职责定位 | 外部依赖 | 内存安全 |
| --- | --- | --- | --- |
| `baka-dovi-core` | RPU 比特流解析、CRC-32、Poly/MMR 重塑引擎、IPTPQc2/PQ/BT.2390 色彩变换、`DOVI_RENDER_WGSL` 与 std140 Uniform 打包 | 0 | `#![forbid(unsafe_code)]` |
| `baka-dovi-container` | 纯 Rust MP4/fMP4 杜比视界解封装器（`dvh1`/`dvhe`/`hev1`/`hvc1`、`dvcC`/`dvvC`、`hvcC`、伴随音轨） | 仅 `baka-dovi-core` | `#![forbid(unsafe_code)]` |
| `baka-dovi-gpu` | 全平台 `wgpu`（DX12 / Metal / Vulkan）GPU P010 渲染器（原生 `R16Unorm+Rg16Unorm`，自动降级 `R16Float`） | `wgpu`, `pollster` | `#![forbid(unsafe_code)]` |
| `baka-dovi-hwdec` | 全平台系统原生硬件 HEVC 10-bit P010 解码器（Windows Media Foundation D3D11VA、macOS VideoToolbox、Linux VA-API/GStreamer） | 仅系统原生 API | 隔离平台 FFI |
| `baka-dovi-cli` | 容器诊断、RPU 提取、GPU/硬解探测、端到端硬解+GPU 出图渲染、着色器导出与性能压测命令行工具 | workspace | `#![forbid(unsafe_code)]` |

## Rust API

```toml
[dependencies]
baka-dovi-core = { path = "crates/baka-dovi-core" }
baka-dovi-container = { path = "crates/baka-dovi-container" }
```

```rust
use baka_dovi_container::DoviTrack;
use baka_dovi_core::{DOVI_RENDER_WGSL, DoviPipeline, OutputTarget};

pub fn prepare_frame_uniforms(mp4_bytes: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let track = DoviTrack::parse(mp4_bytes)?;
    let mut pipeline = DoviPipeline::new();

    for sample in track.samples.iter().take(track.resident_sample_count(mp4_bytes)) {
        for raw_rpu in track.extract_sample_rpus(mp4_bytes, sample) {
            let rpu = pipeline.push_rpu_nalu(raw_rpu)?;
            assert!(rpu.crc32_verified);

            // 生成 3,488 字节 std140 Uniform 载荷，可直接传给 wgpu::Queue::write_buffer
            let uniforms = pipeline
                .build_gpu_uniforms(OutputTarget::SdrBt709 { peak_nits: 203.0 })
                .expect("当前帧元数据就绪");
            let gpu_bytes = uniforms.to_le_bytes();
            let _wgsl = DOVI_RENDER_WGSL;
            return Ok(gpu_bytes);
        }
    }
    Ok(Vec::new())
}
```

`DoviPipeline` 内部维护跨帧状态以支持 `use_prev_vdr_rpu_flag` 复用机制；在 Seek 跳转或切流时调用 `pipeline.reset()` 清空历史状态。

## 输出模式

| 输出目标 | Rust 配置 | 色域与传输特性 | 适用场景 |
| --- | --- | --- | --- |
| SDR 显示器 | `OutputTarget::SdrBt709 { peak_nits: 203.0 }` | BT.709 色域 + sRGB OETF + 动态 L1 BT.2390 EETF | 标准桌面显示器与笔记本屏幕 |
| HDR10 显示器 | `OutputTarget::Hdr10Bt2020 { peak_nits: 1000.0 }` | BT.2020 色域 + SMPTE ST 2084 PQ OETF + BT.2390 EETF | Windows HDR / macOS EDR / HDR 电视 |
| 场景参考线性 RGB | `OutputTarget::LinearBt2020` | 线性 BT.2020 RGB（`1.0 == 10,000 nits`） | 自定义视频合成器与后处理调色管线 |

### 支持范围与边界

- **容器与码流**：MP4/fMP4（`dvh1`、`dvhe`、`hev1`、`hvc1`）、`dvcC`/`dvvC` 配置记录、`hvcC` 长度前缀样本及 Annex-B HEVC `NAL_UNSPEC62` 裸流。
- **RPU 语法全覆盖**：RBSP 防竞争字节脱壳、MPEG-2 CRC-32 强校验、`rpu_data_header`、`vdr_rpu_data_mapping`（1D 分段多项式 1–2 阶 + 3D MMR 1–3 阶）、`vdr_rpu_data_nlq`（Profile 7 线性死区参数），以及 DM v1 与 CM v4.0 / DM v2.x 全部核心扩展块（`L1`、`L2`、`L4`、`L5`、`L6`、`L9`、`L11`、`L254`）。
- **色彩与动态映射**：完整实现 Profile 5 `IPTPQc2` 解码（RPU `ycc_to_rgb` 逆 IPT + ST 2084 PQ EOTF + RPU 逆串扰矩阵 `rgb_to_lms` + BT.2020 Hunt-Pointer-Estevez `LMS -> RGB`）、Profile 8.1/7 BT.2020 YCbCr PQ 解码，以及基于逐帧 Level 1 亮度的 ITU-R BT.2390 Hermite 样条色调映射。
- **零拷贝 GPU 着色器**：内置面向 10-bit P010（`R16Unorm` + `Rg16Unorm`）纹理的 `DOVI_RENDER_WGSL` 生产级着色器。

**明确边界**：HEVC 视频切片解码由 `baka-dovi-hwdec` 调用操作系统原生硬件解码器完成（Windows Media Foundation D3D11VA、macOS VideoToolbox、Linux VA-API/GStreamer），不内置软件 HEVC 解码器；不对 Profile 7 FEL 双层增强纹理执行像素级叠加，也不应用杜比专有 L2/L8 创意微调（Creative Trim）曲线。

## 播放器集成

宿主播放器（如 BakaMusic 阶段二纯 Rust 媒体引擎）负责流媒体拉取、解封装（可直接复用 `baka-dovi-container`）、硬件 HEVC 10-bit 解码、伴随音轨播放与画面呈现。每帧渲染只需四步：

1. 从压缩 HEVC 访问单元中提取 `NAL_UNSPEC62`（调用 `extract_rpu_nalus_from_hvcc_sample` 或 `extract_rpu_nalus_from_annexb`）。
2. 将 RPU 送入 `DoviPipeline::push_rpu_nalu`。
3. 将 `pipeline.build_gpu_uniforms(target).to_le_bytes()`（固定 3,488 字节）写入 `wgpu` Uniform 缓冲区（`@group(0) @binding(0)`）。
4. 绑定硬件解码输出的 P010 `Y` 平面（`@binding(1)`）与 `UV` 平面（`@binding(2)`），使用 `DOVI_RENDER_WGSL` 绘制全屏三角形即可直接呈现正确色彩的杜比视界画面（彻底消除 Profile 5 绿紫偏色）。

详细设计规范见 [DESIGN.md](DESIGN.md)、[核心 API 指南](crates/baka-dovi-core/README.md) 与 [CLI 指南](crates/baka-dovi-cli/README.md)。

## 实测基准

基于真实生产环境 **杜比视界 Profile 5 MV 码流（`dvh1.05.04`、1920×1080 @ 25 fps、CM v4.0 / DM v2.x、单帧 13 个扩展块、`mp4a` 伴随音轨）** 实测：

| 指标 | 实测结果 |
| --- | --- |
| 驻留帧 RPU 解析与 MPEG-2 CRC-32 校验通过率 | 97 / 97（100%） |
| Profile 5 中性灰无彩偏误差（`|R - G|`、`|G - B|`） | `< 1e-4`（线性 BT.2020）、`< 1e-3`（SDR BT.709）、GPU vs CPU `< 0.015` |
| CPU 元数据吞吐 — 完整解析路径（`push_rpu_nalu` + Slicing-by-8 CRC-32） | **1.88 µs/帧**（单线程 **531,871 帧/秒**，`--release`） |
| CPU 元数据吞吐 — 零分配播放热路径（`ingest_rpu_nalu_fast`） | **1.05 µs/帧**（单线程 **949,096 帧/秒**，每帧 0 次堆分配） |
| 操作系统硬件 HEVC 10-bit 解码（Windows D3D11VA P010 + 帧缓冲池，1920×1080） | **1.79 ms/帧**（**557.1 fps**） |
| 实机 GPU 杜比视界渲染吞吐（RTX 4080 DX12，零拷贝 `R16Unorm+Rg16Unorm` P010） | **0.385 ms/帧**（**2,597.2 fps** 上传+渲染；**0.065 ms / 15,459 fps** 零 PCIe 拷贝纯着色器；**1.07 ms / 936.7 fps** 映射 RGBA8 回读） |
| `baka-dovi-core` 与 `baka-dovi-container` 外部依赖数 | **0** |

## 开发

```sh
cargo build --release --locked
cargo test --release --locked
cargo clippy --release --all-targets --locked -- -D warnings
cargo fmt --check
```

播放器联调与性能测量请务必使用 `--release` 构建。

## 许可

采用 [GPL-3.0-or-later](LICENSE)，规范引用与声明见 [NOTICE](NOTICE)。
