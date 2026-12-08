//! Cross-platform `wgpu` (Direct3D 12 / Metal / Vulkan / GLES) GPU renderer
//! for Dolby Vision 10-bit P010 frames.
//!
//! - Uses `R16Unorm` (Y) + `Rg16Unorm` (UV) natively when the GPU adapter supports
//!   `TEXTURE_FORMAT_16BIT_NORM` (standard on DX12, Metal, and desktop Vulkan).
//! - Automatically falls back to `R16Float` + `Rg16Float` on minimal/software adapters
//!   without changing the `DOVI_RENDER_WGSL` shader.
//! - 100% safe Rust (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use baka_dovi_core::{DOVI_RENDER_WGSL, DoviGpuUniforms};
use std::fmt;

/// Cross-platform 10-bit bi-planar P010 frame layout (`Y` + interleaved `UV`).
///
/// Matches the native output of:
/// - Windows Media Foundation / Direct3D 11 (`DXGI_FORMAT_P010`)
/// - macOS VideoToolbox (`kCVPixelFormatType_420YpCbCr10BiPlanarFullRange` / `VideoRange`)
/// - Linux VA-API / GStreamer (`VA_FOURCC_P010` / `P010_10LE`)
///
/// Each 10-bit sample occupies the top 10 bits of a little-endian `u16` (`sample10 << 6`).
#[derive(Debug, Clone)]
pub struct P010FrameView<'a> {
    pub width: u32,
    pub height: u32,
    /// Luma plane (`u16` samples, at least `y_stride_px * height` elements).
    pub y_plane: &'a [u16],
    /// Luma row stride in `u16` elements (`>= width`).
    pub y_stride_px: usize,
    /// Interleaved chroma plane (`[Cb0, Cr0, Cb1, Cr1, ...]`, at least `uv_stride_px * (height/2)` elements).
    pub uv_plane: &'a [u16],
    /// Chroma row stride in `u16` elements (`>= width`, since `width/2` pairs = `width` u16 values).
    pub uv_stride_px: usize,
}

/// GPU adapter & capability summary reported by [`DoviGpuRenderer::adapter_info`].
#[derive(Debug, Clone)]
pub struct GpuAdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub native_p010_unorm: bool,
}

#[derive(Debug)]
pub enum GpuError {
    NoAdapter,
    RequestDevice(String),
    InvalidDimensions(u32, u32),
    InvalidPlaneBuffer(&'static str),
    InvalidUniformLength(usize),
    ReadbackFailed(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no compatible wgpu GPU adapter found"),
            Self::RequestDevice(msg) => write!(f, "failed to acquire wgpu device: {msg}"),
            Self::InvalidDimensions(w, h) => {
                write!(
                    f,
                    "invalid P010 frame dimensions {w}x{h} (must be even and non-zero)"
                )
            }
            Self::InvalidPlaneBuffer(msg) => write!(f, "invalid P010 plane buffer: {msg}"),
            Self::InvalidUniformLength(n) => {
                write!(
                    f,
                    "expected 3488-byte Dolby Vision uniform buffer, got {n} bytes"
                )
            }
            Self::ReadbackFailed(msg) => write!(f, "GPU texture readback failed: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}

pub type Result<T> = std::result::Result<T, GpuError>;

const DOVI_UNIFORM_BYTES: u64 = 3488;

/// Stateful `wgpu` Dolby Vision renderer supporting both live swapchain render passes
/// and headless offscreen RGBA8/RGBA16F readback.
pub struct DoviGpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    summary: GpuAdapterSummary,
    target_format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    // Cached P010 source textures for fast per-frame upload
    cached_size: (u32, u32),
    tex_y: Option<wgpu::Texture>,
    tex_uv: Option<wgpu::Texture>,
    bind_group: Option<wgpu::BindGroup>,
    // Cached offscreen render target & readback staging buffer (zero per-frame GPU allocation)
    offscreen_size: (u32, u32),
    offscreen_tex: Option<wgpu::Texture>,
    offscreen_view: Option<wgpu::TextureView>,
    readback_buf: Option<wgpu::Buffer>,
    readback_padded_row: u32,
    // Reusable scratch buffers for non-native R16Float fallback only
    fallback_y_bytes: Vec<u8>,
    fallback_uv_bytes: Vec<u8>,
    // Track last uploaded uniform bytes to skip redundant queue.write_buffer on identical frames
    last_uniforms_hash: Option<u64>,
}

impl DoviGpuRenderer {
    /// Create a headless `wgpu` renderer using the best available system GPU
    /// (Direct3D 12 / Vulkan on Windows, Metal on macOS, Vulkan / GL on Linux).
    pub fn new_headless(target_format: wgpu::TextureFormat) -> Result<Self> {
        let default_backends = if cfg!(target_os = "windows") {
            wgpu::Backends::DX12
        } else if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::VULKAN | wgpu::Backends::GL
        };
        let backends = wgpu::Backends::from_env().unwrap_or(default_backends);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or(GpuError::NoAdapter)?;

        let info = adapter.get_info();
        let supports_16bit_norm = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);

        let required_features = if supports_16bit_norm {
            wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("baka-dovi-gpu-device"),
                required_features,
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| GpuError::RequestDevice(e.to_string()))?;

        let summary = GpuAdapterSummary {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            native_p010_unorm: supports_16bit_norm,
        };

        Ok(Self::from_device_queue(
            device,
            queue,
            summary,
            target_format,
        ))
    }

    /// Construct a renderer on an existing host `wgpu::Device` and `wgpu::Queue`
    /// (for zero-overhead integration into a Tauri/winit/egui/iced video swapchain).
    pub fn from_device_queue(
        device: wgpu::Device,
        queue: wgpu::Queue,
        summary: GpuAdapterSummary,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("baka-dovi-wgsl"),
            source: wgpu::ShaderSource::Wgsl(DOVI_RENDER_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("baka-dovi-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(DOVI_UNIFORM_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("baka-dovi-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("baka-dovi-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("baka-dovi-uniforms"),
            size: DOVI_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("baka-dovi-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        Self {
            device,
            queue,
            summary,
            target_format,
            pipeline,
            bind_group_layout,
            uniform_buffer,
            sampler,
            cached_size: (0, 0),
            tex_y: None,
            tex_uv: None,
            bind_group: None,
            offscreen_size: (0, 0),
            offscreen_tex: None,
            offscreen_view: None,
            readback_buf: None,
            readback_padded_row: 0,
            fallback_y_bytes: Vec::new(),
            fallback_uv_bytes: Vec::new(),
            last_uniforms_hash: None,
        }
    }

    pub fn adapter_info(&self) -> &GpuAdapterSummary {
        &self.summary
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Upload a P010 frame (`Y` + `UV`) and Dolby Vision frame uniforms, then record a
    /// full-screen GPU render pass into `target_view` (e.g. a window swapchain view).
    pub fn render_into_view(
        &mut self,
        frame: &P010FrameView<'_>,
        uniforms: &DoviGpuUniforms,
        target_view: &wgpu::TextureView,
    ) -> Result<()> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("baka-dovi-render-encoder"),
            });
        self.upload_and_encode(frame, uniforms, target_view, &mut encoder)?;
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Create a bind group for externally imported zero-copy GPU P010 textures
    /// (for example DXGI shared textures, macOS `IOSurface`, or Linux DMA-BUF).
    pub fn create_external_p010_bind_group(
        &self,
        view_y: &wgpu::TextureView,
        view_uv: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("baka-dovi-external-p010-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(view_y),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(view_uv),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Render directly from an externally bound GPU P010 bind group (zero PCIe texture upload).
    pub fn render_with_bind_group(
        &mut self,
        bind_group: &wgpu::BindGroup,
        uniforms: &DoviGpuUniforms,
        target_view: &wgpu::TextureView,
    ) -> Result<()> {
        self.upload_uniforms_if_changed(uniforms)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("baka-dovi-ext-render-encoder"),
            });
        self.encode_render_pass_with(bind_group, target_view, &mut encoder);
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Execute the WGSL shader directly on already-resident GPU P010 textures (zero PCIe upload),
    /// useful for measuring pure shader throughput or re-rendering with updated uniforms/target.
    pub fn render_resident_offscreen(&mut self, uniforms: &DoviGpuUniforms) -> Result<()> {
        if self.bind_group.is_none() || self.offscreen_view.is_none() {
            return Err(GpuError::InvalidPlaneBuffer(
                "no resident P010 textures uploaded yet",
            ));
        }
        self.upload_uniforms_if_changed(uniforms)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("baka-dovi-resident-encoder"),
            });
        let target_view = self.offscreen_view.as_ref().expect("offscreen view ready");
        self.encode_render_pass(target_view, &mut encoder);
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Execute the full Dolby Vision WGSL pipeline on the GPU and invoke `f` directly on the
    /// mapped staging buffer (`(mapped_bytes, padded_bytes_per_row)`) with zero extra 8 MB CPU copy.
    pub fn render_to_rgba8_with<R>(
        &mut self,
        frame: &P010FrameView<'_>,
        uniforms: &DoviGpuUniforms,
        f: impl FnOnce(&[u8], u32) -> R,
    ) -> Result<R> {
        if frame.width == 0
            || frame.height == 0
            || !frame.width.is_multiple_of(2)
            || !frame.height.is_multiple_of(2)
        {
            return Err(GpuError::InvalidDimensions(frame.width, frame.height));
        }

        self.ensure_offscreen_resources(frame.width, frame.height);
        self.upload_inputs(frame, uniforms)?;

        let target_tex = self.offscreen_tex.as_ref().expect("offscreen tex ready");
        let target_view = self.offscreen_view.as_ref().expect("offscreen view ready");
        let readback_buf = self.readback_buf.as_ref().expect("readback buf ready");
        let padded_bytes_per_row = self.readback_padded_row;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("baka-dovi-offscreen-encoder"),
            });
        self.encode_render_pass(target_view, &mut encoder);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(frame.height),
                },
            },
            wgpu::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::ReadbackFailed(e.to_string()))?
            .map_err(|e| GpuError::ReadbackFailed(e.to_string()))?;

        let mapped = slice.get_mapped_range();
        let ret = f(&mapped, padded_bytes_per_row);
        drop(mapped);
        readback_buf.unmap();
        Ok(ret)
    }

    /// Execute the full Dolby Vision WGSL pipeline on the GPU into cached offscreen VRAM
    /// without CPU readback (measures steady-state swapchain GPU render throughput).
    pub fn render_offscreen(
        &mut self,
        frame: &P010FrameView<'_>,
        uniforms: &DoviGpuUniforms,
    ) -> Result<()> {
        if frame.width == 0
            || frame.height == 0
            || !frame.width.is_multiple_of(2)
            || !frame.height.is_multiple_of(2)
        {
            return Err(GpuError::InvalidDimensions(frame.width, frame.height));
        }
        self.ensure_offscreen_resources(frame.width, frame.height);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("baka-dovi-offscreen-encoder"),
            });
        self.upload_inputs(frame, uniforms)?;
        let target_view = self.offscreen_view.as_ref().expect("offscreen view ready");
        self.encode_render_pass(target_view, &mut encoder);
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Block until all submitted GPU work has completed.
    pub fn wait_idle(&self) {
        self.device.poll(wgpu::Maintain::Wait);
    }

    /// Execute the full Dolby Vision WGSL pipeline on the GPU and read back tightly-packed
    /// `RGBA8` pixels into `out` (`width * height * 4` bytes), reusing cached GPU textures
    /// and staging buffers with zero per-frame VRAM allocations.
    pub fn render_to_rgba8_into(
        &mut self,
        frame: &P010FrameView<'_>,
        uniforms: &DoviGpuUniforms,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if frame.width == 0
            || frame.height == 0
            || !frame.width.is_multiple_of(2)
            || !frame.height.is_multiple_of(2)
        {
            return Err(GpuError::InvalidDimensions(frame.width, frame.height));
        }

        self.ensure_offscreen_resources(frame.width, frame.height);
        self.upload_inputs(frame, uniforms)?;

        let target_tex = self.offscreen_tex.as_ref().expect("offscreen tex ready");
        let target_view = self.offscreen_view.as_ref().expect("offscreen view ready");
        let readback_buf = self.readback_buf.as_ref().expect("readback buf ready");
        let padded_bytes_per_row = self.readback_padded_row;
        let unpadded_bytes_per_row = frame.width * 4;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("baka-dovi-offscreen-encoder"),
            });
        self.encode_render_pass(target_view, &mut encoder);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(frame.height),
                },
            },
            wgpu::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::ReadbackFailed(e.to_string()))?
            .map_err(|e| GpuError::ReadbackFailed(e.to_string()))?;

        let mapped = slice.get_mapped_range();
        let total_bytes = (frame.width * frame.height * 4) as usize;
        out.clear();
        out.reserve(total_bytes);
        let is_bgra = matches!(
            self.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        if !is_bgra && padded_bytes_per_row == unpadded_bytes_per_row {
            out.extend_from_slice(&mapped[..total_bytes]);
        } else {
            for row in 0..frame.height as usize {
                let start = row * padded_bytes_per_row as usize;
                let row_slice = &mapped[start..start + unpadded_bytes_per_row as usize];
                if is_bgra {
                    for px in row_slice.as_chunks::<4>().0 {
                        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                    }
                } else {
                    out.extend_from_slice(row_slice);
                }
            }
        }
        drop(mapped);
        readback_buf.unmap();
        Ok(())
    }

    /// Execute the full Dolby Vision WGSL pipeline on the GPU and read back tightly-packed
    /// `RGBA8` pixels (`width * height * 4` bytes).
    pub fn render_to_rgba8(
        &mut self,
        frame: &P010FrameView<'_>,
        uniforms: &DoviGpuUniforms,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity((frame.width * frame.height * 4) as usize);
        self.render_to_rgba8_into(frame, uniforms, &mut out)?;
        Ok(out)
    }

    fn ensure_offscreen_resources(&mut self, width: u32, height: u32) {
        if self.offscreen_size == (width, height) && self.offscreen_tex.is_some() {
            return;
        }
        let target_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("baka-dovi-offscreen-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let readback_size = u64::from(padded_bytes_per_row) * u64::from(height);

        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("baka-dovi-readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.offscreen_size = (width, height);
        self.offscreen_tex = Some(target_tex);
        self.offscreen_view = Some(target_view);
        self.readback_buf = Some(readback_buf);
        self.readback_padded_row = padded_bytes_per_row;
    }

    fn upload_and_encode(
        &mut self,
        frame: &P010FrameView<'_>,
        uniforms: &DoviGpuUniforms,
        target_view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        self.upload_inputs(frame, uniforms)?;
        self.encode_render_pass(target_view, encoder);
        Ok(())
    }

    fn upload_uniforms_if_changed(&mut self, uniforms: &DoviGpuUniforms) -> Result<()> {
        #[cfg(target_endian = "little")]
        let uniform_bytes: &[u8] = bytemuck::cast_slice(&uniforms.floats);
        #[cfg(not(target_endian = "little"))]
        let uniform_arr = uniforms.to_le_bytes_array();
        #[cfg(not(target_endian = "little"))]
        let uniform_bytes: &[u8] = &uniform_arr;

        if uniform_bytes.len() as u64 != DOVI_UNIFORM_BYTES {
            return Err(GpuError::InvalidUniformLength(uniform_bytes.len()));
        }

        // Fast FNV-1a 64-bit hash over 8-byte words to skip redundant uniform uploads
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for chunk in uniform_bytes.as_chunks::<8>().0 {
            h ^= u64::from_ne_bytes(*chunk);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        if self.last_uniforms_hash != Some(h) {
            self.queue
                .write_buffer(&self.uniform_buffer, 0, uniform_bytes);
            self.last_uniforms_hash = Some(h);
        }
        Ok(())
    }

    fn upload_inputs(
        &mut self,
        frame: &P010FrameView<'_>,
        uniforms: &DoviGpuUniforms,
    ) -> Result<()> {
        if frame.width == 0
            || frame.height == 0
            || !frame.width.is_multiple_of(2)
            || !frame.height.is_multiple_of(2)
        {
            return Err(GpuError::InvalidDimensions(frame.width, frame.height));
        }
        let uv_w = frame.width / 2;
        let uv_h = frame.height / 2;
        if frame.y_stride_px < frame.width as usize
            || frame.y_plane.len() < frame.y_stride_px * frame.height as usize
        {
            return Err(GpuError::InvalidPlaneBuffer(
                "Y plane too small for stride/height",
            ));
        }
        if frame.uv_stride_px < frame.width as usize
            || frame.uv_plane.len() < frame.uv_stride_px * uv_h as usize
        {
            return Err(GpuError::InvalidPlaneBuffer(
                "UV plane too small for stride/height",
            ));
        }

        self.upload_uniforms_if_changed(uniforms)?;

        self.ensure_source_textures(frame.width, frame.height);

        let tex_y = self.tex_y.as_ref().expect("Y texture initialized");
        let tex_uv = self.tex_uv.as_ref().expect("UV texture initialized");

        #[cfg(target_endian = "little")]
        if self.summary.native_p010_unorm {
            // Fast path: ZERO-COPY strided P010 texture upload via bytemuck
            let y_slice = &frame.y_plane[..frame.y_stride_px * frame.height as usize];
            let uv_slice = &frame.uv_plane[..frame.uv_stride_px * uv_h as usize];

            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex_y,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(y_slice),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((frame.y_stride_px * 2) as u32),
                    rows_per_image: Some(frame.height),
                },
                wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
            );

            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex_uv,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(uv_slice),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((frame.uv_stride_px * 2) as u32),
                    rows_per_image: Some(uv_h),
                },
                wgpu::Extent3d {
                    width: uv_w,
                    height: uv_h,
                    depth_or_array_layers: 1,
                },
            );
            return Ok(());
        }

        // Software/big-endian fallback: reuse scratch Vec<u8> buffers (zero steady-state alloc)
        pack_plane_bytes_into(
            frame.y_plane,
            frame.width as usize,
            frame.height as usize,
            frame.y_stride_px,
            self.summary.native_p010_unorm,
            &mut self.fallback_y_bytes,
        );
        pack_plane_bytes_into(
            frame.uv_plane,
            frame.width as usize,
            uv_h as usize,
            frame.uv_stride_px,
            self.summary.native_p010_unorm,
            &mut self.fallback_uv_bytes,
        );

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex_y,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.fallback_y_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(frame.width * 2),
                rows_per_image: Some(frame.height),
            },
            wgpu::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex_uv,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.fallback_uv_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(uv_w * 4),
                rows_per_image: Some(uv_h),
            },
            wgpu::Extent3d {
                width: uv_w,
                height: uv_h,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    fn encode_render_pass(
        &self,
        target_view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let bind_group = self.bind_group.as_ref().expect("bind group initialized");
        self.encode_render_pass_with(bind_group, target_view, encoder);
    }

    fn encode_render_pass_with(
        &self,
        bind_group: &wgpu::BindGroup,
        target_view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("baka-dovi-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    fn ensure_source_textures(&mut self, width: u32, height: u32) {
        if self.cached_size == (width, height) && self.bind_group.is_some() {
            return;
        }
        let (y_fmt, uv_fmt) = if self.summary.native_p010_unorm {
            (
                wgpu::TextureFormat::R16Unorm,
                wgpu::TextureFormat::Rg16Unorm,
            )
        } else {
            (
                wgpu::TextureFormat::R16Float,
                wgpu::TextureFormat::Rg16Float,
            )
        };

        let tex_y = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("baka-dovi-p010-y"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: y_fmt,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let tex_uv = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("baka-dovi-p010-uv"),
            size: wgpu::Extent3d {
                width: width / 2,
                height: height / 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: uv_fmt,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let view_y = tex_y.create_view(&wgpu::TextureViewDescriptor::default());
        let view_uv = tex_uv.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("baka-dovi-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view_y),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view_uv),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        self.cached_size = (width, height);
        self.tex_y = Some(tex_y);
        self.tex_uv = Some(tex_uv);
        self.bind_group = Some(bind_group);
    }
}

fn pack_plane_bytes_into(
    src: &[u16],
    row_elems: usize,
    rows: usize,
    stride_elems: usize,
    native_unorm: bool,
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(row_elems * rows * 2);
    for r in 0..rows {
        let row = &src[r * stride_elems..r * stride_elems + row_elems];
        if native_unorm {
            for &sample in row {
                out.extend_from_slice(&sample.to_le_bytes());
            }
        } else {
            for &sample in row {
                let norm = f32::from(sample) / 65535.0;
                out.extend_from_slice(&f32_to_f16_bits(norm).to_le_bytes());
            }
        }
    }
}

/// Pure-Rust IEEE-754 binary32 -> binary16 encoder for `R16Float`/`Rg16Float` fallback.
#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - exp);
        return sign | (m as u16);
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use baka_dovi_core::{DoviPipeline, OutputTarget};

    const PROFILE5_RPU_HEX: &str = concat!(
        "7c01190809004061b6506e20000401f150a6401002bc26801ffc00fffa80139c",
        "3021dee035c2f420a8183eb535d30c6a33218a82b0454720960af7903aa12578",
        "3f7b0fdbdb966a87746ee9137479093faa2aeb1b70af29f0ed6ca8e59edd2c18",
        "97dc39428981d71058e8a48269f6b8cfa5766a64d7cd9f1cf1d4c9d317440000",
        "63e0d224001f8b6088640000217d4ae000000300010000030001000003000857",
        "3fd47fd47fd468573fd47fd47fd468573fffe0000003000003000003000c8401",
        "f01c2a1030080057e26680c028216bd7ee6178008004000180564702f000f570",
        "010008000300b01e006001ffa002001000080881a40a20140000030000030000",
        "030048301f40000811f81109c0301c0040030a80b08018008008008008008004",
        "120460a189f300000303050ccf9800013fe0002024df31a480"
    );

    fn decode_hex(s: &str) -> Vec<u8> {
        s.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| {
                (((p[0] as char).to_digit(16).unwrap() as u8) << 4)
                    | ((p[1] as char).to_digit(16).unwrap() as u8)
            })
            .collect()
    }

    #[test]
    fn gpu_wgsl_matches_cpu_reference_on_profile5_p010() {
        let mut renderer = match DoviGpuRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm) {
            Ok(r) => r,
            Err(GpuError::NoAdapter) => return, // Skip gracefully on adapterless headless CI
            Err(e) => panic!("unexpected wgpu init error: {e}"),
        };

        let mut pipeline = DoviPipeline::new();
        pipeline
            .push_rpu_nalu(&decode_hex(PROFILE5_RPU_HEX))
            .expect("valid Profile 5 RPU");

        let target = OutputTarget::SdrBt709 { peak_nits: 203.0 };
        let uniforms = pipeline.build_gpu_uniforms(target).unwrap();

        // Neutral grey in BL space for this RPU frame
        let y_norm = 0.50f64;
        let cb_norm: f64 = (0.5 + 0.088_42) / 1.393_92;
        let cr_norm: f64 = (0.5 + 0.110_87) / 1.394_19;

        let y_u16 = (y_norm * 65535.0).round() as u16;
        let cb_u16 = (cb_norm * 65535.0).round() as u16;
        let cr_u16 = (cr_norm * 65535.0).round() as u16;

        let width = 16u32;
        let height = 16u32;
        let y_plane = vec![y_u16; (width * height) as usize];
        let mut uv_plane = Vec::with_capacity((width * (height / 2)) as usize);
        for _ in 0..(width / 2 * (height / 2)) {
            uv_plane.push(cb_u16);
            uv_plane.push(cr_u16);
        }

        let frame = P010FrameView {
            width,
            height,
            y_plane: &y_plane,
            y_stride_px: width as usize,
            uv_plane: &uv_plane,
            uv_stride_px: width as usize,
        };

        let rgba = renderer
            .render_to_rgba8(&frame, &uniforms)
            .expect("GPU render succeeds");
        assert_eq!(rgba.len(), (width * height * 4) as usize);

        // Compare center GPU pixel against CPU reference pipeline
        let cpu = pipeline
            .render_pixel(
                [
                    f64::from(y_u16) / 65535.0,
                    f64::from(cb_u16) / 65535.0,
                    f64::from(cr_u16) / 65535.0,
                ],
                target,
            )
            .unwrap();
        let center = ((height / 2) * width + (width / 2)) as usize * 4;
        let gpu_rgb = [
            f64::from(rgba[center]) / 255.0,
            f64::from(rgba[center + 1]) / 255.0,
            f64::from(rgba[center + 2]) / 255.0,
        ];
        for c in 0..3 {
            assert!(
                (gpu_rgb[c] - cpu[c]).abs() < 0.015,
                "GPU/CPU mismatch on channel {c}: gpu={gpu_rgb:?} cpu={cpu:?} adapter={:?}",
                renderer.adapter_info()
            );
        }
        // Verify neutral grey output (no green/magenta Profile 5 shift)
        assert!(
            (gpu_rgb[0] - gpu_rgb[1]).abs() < 0.015 && (gpu_rgb[1] - gpu_rgb[2]).abs() < 0.015,
            "expected neutral grey, got {gpu_rgb:?}"
        );
    }
}
