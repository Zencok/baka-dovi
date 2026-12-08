//! Windows Media Foundation HEVC 10-bit Hardware Decoder (`IMFTransform` + D3D11VA `IMFDXGIDeviceManager`).
//!
//! Uses Windows' built-in / Store HEVC Video Extension MFT with Direct3D 11 DXVA2/D3D11VA
//! hardware acceleration (NVIDIA NVDEC, Intel QuickSync, AMD VCN) and outputs native 10-bit
//! `MFVideoFormat_P010` frames (with graceful fallback to `MFVideoFormat_NV12` upconverted to P010).

use crate::{
    HevcDecoderConfig, HwHevcDecoder, HwdecCapabilities, HwdecError, P010Frame, Result,
    hvcc::{HevcParameterSets, hvcc_sample_to_annexb_into},
};
use std::{ffi::c_void, ptr};
use windows::{
    Win32::{
        Foundation::{E_NOTIMPL, RPC_E_CHANGED_MODE},
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1},
            Direct3D11::{
                D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
                D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, D3D11CreateDevice,
                ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Texture2D,
            },
            Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_FORMAT_P010},
        },
        Media::MediaFoundation::{
            IMF2DBuffer, IMFActivate, IMFDXGIBuffer, IMFDXGIDeviceManager, IMFMediaBuffer,
            IMFMediaType, IMFSample, IMFTransform, MF_E_NOTACCEPTING,
            MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE, MF_MT_DEFAULT_STRIDE,
            MF_MT_FRAME_SIZE, MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_MPEG_SEQUENCE_HEADER,
            MF_MT_SUBTYPE, MF_TRANSFORM_ASYNC, MF_TRANSFORM_ASYNC_UNLOCK, MF_VERSION,
            MFCreateDXGIDeviceManager, MFCreateMediaType, MFCreateMemoryBuffer, MFCreateSample,
            MFMediaType_Video, MFSTARTUP_NOSOCKET, MFShutdown, MFStartup,
            MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ASYNCMFT, MFT_ENUM_FLAG_HARDWARE,
            MFT_ENUM_FLAG_LOCALMFT, MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT,
            MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
            MFT_MESSAGE_NOTIFY_END_OF_STREAM, MFT_MESSAGE_NOTIFY_START_OF_STREAM,
            MFT_MESSAGE_SET_D3D_MANAGER, MFT_OUTPUT_DATA_BUFFER,
            MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES, MFT_OUTPUT_STREAM_PROVIDES_SAMPLES,
            MFT_REGISTER_TYPE_INFO, MFTEnumEx, MFVideoFormat_HEVC, MFVideoFormat_NV12,
            MFVideoFormat_P010, MFVideoInterlace_Progressive,
        },
        System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree},
    },
    core::{GUID, IUnknown, Interface},
};

/// Probe Windows Media Foundation HEVC decoder availability and D3D11VA support.
pub fn probe() -> HwdecCapabilities {
    let com_ok = unsafe {
        let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
        hr.is_ok() || hr == RPC_E_CHANGED_MODE
    };
    if !com_ok {
        return HwdecCapabilities {
            platform: "windows",
            backend: "Windows Media Foundation".into(),
            hardware_available: false,
            detail: "COM initialization failed".into(),
        };
    }

    let mf_ok = unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET).is_ok() };
    if !mf_ok {
        return HwdecCapabilities {
            platform: "windows",
            backend: "Windows Media Foundation".into(),
            hardware_available: false,
            detail: "MFStartup failed".into(),
        };
    }

    let input_info = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: MFVideoFormat_HEVC,
    };

    let mut count = 0u32;
    let mut activates: *mut Option<IMFActivate> = ptr::null_mut();
    let flags = MFT_ENUM_FLAG_HARDWARE
        | MFT_ENUM_FLAG_SYNCMFT
        | MFT_ENUM_FLAG_ASYNCMFT
        | MFT_ENUM_FLAG_LOCALMFT
        | MFT_ENUM_FLAG_SORTANDFILTER;
    let hr = unsafe {
        MFTEnumEx(
            MFT_CATEGORY_VIDEO_DECODER,
            flags,
            Some(&input_info),
            None,
            &mut activates,
            &mut count,
        )
    };

    if hr.is_ok() && !activates.is_null() {
        unsafe {
            let slice = std::slice::from_raw_parts_mut(activates, count as usize);
            for act in slice {
                let _ = act.take();
            }
            CoTaskMemFree(Some(activates as *const c_void));
        }
    }

    let d3d_ok = create_d3d11_video_device().is_ok();
    unsafe {
        let _ = MFShutdown();
    }

    if count > 0 {
        HwdecCapabilities {
            platform: "windows",
            backend: if d3d_ok {
                "Windows Media Foundation (D3D11VA P010)".into()
            } else {
                "Windows Media Foundation (Software MFT P010)".into()
            },
            hardware_available: d3d_ok,
            detail: format!(
                "found {count} registered HEVC MFT decoder(s); D3D11 video device {}",
                if d3d_ok { "ready" } else { "unavailable" }
            ),
        }
    } else {
        HwdecCapabilities {
            platform: "windows",
            backend: "Windows Media Foundation".into(),
            hardware_available: false,
            detail:
                "no HEVC Media Foundation MFT registered (install Microsoft HEVC Video Extensions)"
                    .into(),
        }
    }
}

pub struct WindowsMfHevcDecoder {
    mft: IMFTransform,
    d3d_device: Option<ID3D11Device>,
    d3d_context: Option<ID3D11DeviceContext>,
    _dxgi_manager: Option<IMFDXGIDeviceManager>,
    staging_tex: Option<ID3D11Texture2D>,
    staging_desc: Option<(
        u32,
        u32,
        windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    )>,
    params: HevcParameterSets,
    display_width: u32,
    display_height: u32,
    width: u32,
    height: u32,
    output_is_p010: bool,
    output_stride_bytes: usize,
    mft_provides_samples: bool,
    output_cb_size: usize,
    hardware_accelerated: bool,
    backend_label: String,
    sent_param_sets: bool,
    annexb_scratch: Vec<u8>,
    frame_pool: Vec<P010Frame>,
}

impl WindowsMfHevcDecoder {
    pub fn new(config: HevcDecoderConfig) -> Result<Self> {
        let params = HevcParameterSets::parse_hvcc(&config.hvcc)?;

        unsafe {
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            if hr.is_err() && hr != RPC_E_CHANGED_MODE {
                return Err(HwdecError::BackendFailure(format!(
                    "CoInitializeEx failed: {hr}"
                )));
            }
            MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET)
                .map_err(|e| HwdecError::BackendFailure(format!("MFStartup failed: {e}")))?;
        }

        let input_info = MFT_REGISTER_TYPE_INFO {
            guidMajorType: MFMediaType_Video,
            guidSubtype: MFVideoFormat_HEVC,
        };

        // Prefer synchronous MFTs first (Microsoft's HEVC Video Extension supports D3D11VA synchronously),
        // then fall back to hardware/async MFTs if needed.
        let mft = activate_hevc_mft(&input_info)?;

        // Try attaching a D3D11 video device for true DXVA2/D3D11VA hardware acceleration.
        let mut d3d_device = None;
        let mut d3d_context = None;
        let mut dxgi_manager = None;
        let mut hardware_accelerated = false;

        if let Ok((dev, ctx, mgr)) = create_d3d11_video_device() {
            let mgr_unk: IUnknown = mgr.cast().map_err(|e| {
                HwdecError::BackendFailure(format!("IMFDXGIDeviceManager cast failed: {e}"))
            })?;
            let hr = unsafe {
                mft.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, mgr_unk.as_raw() as usize)
            };
            if hr.is_ok() {
                hardware_accelerated = true;
                d3d_device = Some(dev);
                d3d_context = Some(ctx);
                dxgi_manager = Some(mgr);
            }
        }

        // Configure HEVC input media type with Annex-B VPS/SPS/PPS sequence header.
        let input_type: IMFMediaType = unsafe { MFCreateMediaType() }
            .map_err(|e| HwdecError::BackendFailure(format!("MFCreateMediaType: {e}")))?;
        unsafe {
            input_type
                .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                .map_err(|e| HwdecError::BackendFailure(format!("SetGUID major: {e}")))?;
            input_type
                .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_HEVC)
                .map_err(|e| HwdecError::BackendFailure(format!("SetGUID HEVC: {e}")))?;
            input_type
                .SetUINT64(
                    &MF_MT_FRAME_SIZE,
                    (u64::from(config.width) << 32) | u64::from(config.height),
                )
                .map_err(|e| HwdecError::BackendFailure(format!("SetUINT64 size: {e}")))?;
            input_type
                .SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)
                .map_err(|e| HwdecError::BackendFailure(format!("SetUINT32 interlace: {e}")))?;
            let seq_hdr = params.to_annexb();
            let _ = input_type.SetBlob(&MF_MT_MPEG_SEQUENCE_HEADER, &seq_hdr);

            mft.SetInputType(0, &input_type, 0)
                .map_err(|e| HwdecError::BackendFailure(format!("SetInputType(HEVC): {e}")))?;
        }

        let (output_is_p010, out_w, out_h, out_stride) =
            select_best_output_type(&mft, config.width, config.height)?;
        let out_info = unsafe { mft.GetOutputStreamInfo(0) }
            .map_err(|e| HwdecError::BackendFailure(format!("GetOutputStreamInfo: {e}")))?;
        let mft_provides_samples = (out_info.dwFlags
            & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32
                | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0 as u32))
            != 0;

        unsafe {
            let _ = mft.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
            let _ = mft.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
        }

        let fmt_name = if output_is_p010 { "P010" } else { "NV12->P010" };
        let accel_name = if hardware_accelerated {
            "D3D11VA"
        } else {
            "Software MFT"
        };
        let backend_label = format!("Windows Media Foundation ({accel_name} {fmt_name})");

        Ok(Self {
            mft,
            d3d_device,
            d3d_context,
            _dxgi_manager: dxgi_manager,
            staging_tex: None,
            staging_desc: None,
            params,
            display_width: config.width,
            display_height: config.height,
            width: out_w,
            height: out_h,
            output_is_p010,
            output_stride_bytes: out_stride,
            mft_provides_samples,
            output_cb_size: out_info.cbSize as usize,
            hardware_accelerated,
            backend_label,
            sent_param_sets: false,
            annexb_scratch: Vec::with_capacity(256 * 1024),
            frame_pool: Vec::with_capacity(4),
        })
    }

    fn drain_available(&mut self) -> Result<Vec<P010Frame>> {
        let mut frames = Vec::new();
        loop {
            let allocated_sample = if self.mft_provides_samples {
                None
            } else {
                let sample: IMFSample = unsafe { MFCreateSample() }
                    .map_err(|e| HwdecError::BackendFailure(format!("MFCreateSample: {e}")))?;
                let min_bytes =
                    (self.width as usize * self.height as usize * 3).max(self.output_cb_size);
                let buf: IMFMediaBuffer = unsafe { MFCreateMemoryBuffer(min_bytes as u32) }
                    .map_err(|e| {
                        HwdecError::BackendFailure(format!("MFCreateMemoryBuffer: {e}"))
                    })?;
                unsafe {
                    sample
                        .AddBuffer(&buf)
                        .map_err(|e| HwdecError::BackendFailure(format!("AddBuffer: {e}")))?;
                }
                Some(sample)
            };

            let mut out_buf = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: std::mem::ManuallyDrop::new(allocated_sample),
                dwStatus: 0,
                pEvents: std::mem::ManuallyDrop::new(None),
            }];
            let mut status = 0u32;

            let hr = unsafe { self.mft.ProcessOutput(0, &mut out_buf, &mut status) };
            let produced_sample = unsafe { std::mem::ManuallyDrop::take(&mut out_buf[0].pSample) };
            let _events = unsafe { std::mem::ManuallyDrop::take(&mut out_buf[0].pEvents) };

            match hr {
                Ok(()) => {
                    if let Some(sample) = produced_sample
                        && let Some(frame) = self.extract_frame(&sample)?
                    {
                        frames.push(frame);
                    }
                }
                Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => {
                    break;
                }
                Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    let (is_p010, w, h, stride) =
                        select_best_output_type(&self.mft, self.width, self.height)?;
                    if let Ok(out_info) = unsafe { self.mft.GetOutputStreamInfo(0) } {
                        self.mft_provides_samples = (out_info.dwFlags
                            & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32
                                | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0 as u32))
                            != 0;
                        self.output_cb_size = out_info.cbSize as usize;
                    }
                    self.output_is_p010 = is_p010;
                    self.width = w;
                    self.height = h;
                    self.output_stride_bytes = stride;
                    let fmt_name = if is_p010 { "P010" } else { "NV12->P010" };
                    let accel_name = if self.hardware_accelerated {
                        "D3D11VA"
                    } else {
                        "Software MFT"
                    };
                    self.backend_label =
                        format!("Windows Media Foundation ({accel_name} {fmt_name})");
                    continue;
                }
                Err(e) => {
                    return Err(HwdecError::BackendFailure(format!(
                        "MFT ProcessOutput failed: {e}"
                    )));
                }
            }
        }
        Ok(frames)
    }

    fn extract_frame(&mut self, sample: &IMFSample) -> Result<Option<P010Frame>> {
        let pts = unsafe { sample.GetSampleTime().unwrap_or(0) };
        let buffer: IMFMediaBuffer = unsafe { sample.GetBufferByIndex(0) }
            .map_err(|e| HwdecError::BackendFailure(format!("GetBufferByIndex: {e}")))?;

        // Fast Path A: Direct3D 11 hardware texture (`IMFDXGIBuffer`)
        if let Ok(dxgi_buf) = buffer.cast::<IMFDXGIBuffer>() {
            let mut tex_ptr: *mut c_void = ptr::null_mut();
            let got_tex = unsafe {
                dxgi_buf
                    .GetResource(&ID3D11Texture2D::IID, &mut tex_ptr)
                    .is_ok()
            };
            if got_tex && !tex_ptr.is_null() {
                let tex = unsafe { ID3D11Texture2D::from_raw(tex_ptr) };
                let subresource = unsafe { dxgi_buf.GetSubresourceIndex().unwrap_or(0) };
                return self
                    .readback_d3d11_texture(&tex, subresource, pts)
                    .map(Some);
            }
        }

        // Path B: System-memory `IMF2DBuffer` or contiguous `IMFMediaBuffer`
        let width = self.width as usize;
        let height = self.height as usize;

        if let Ok(buf2d) = buffer.cast::<IMF2DBuffer>() {
            let mut scan0: *mut u8 = ptr::null_mut();
            let mut pitch: i32 = 0;
            if unsafe { buf2d.Lock2D(&mut scan0, &mut pitch).is_ok() } && !scan0.is_null() {
                let stride_bytes = pitch.unsigned_abs() as usize;
                let pooled = self.frame_pool.pop();
                let frame = unsafe {
                    copy_raw_planes_to_p010(
                        scan0,
                        stride_bytes,
                        width,
                        height,
                        height,
                        self.output_is_p010,
                        pts,
                        self.hardware_accelerated,
                        pooled,
                    )
                };
                unsafe {
                    let _ = buf2d.Unlock2D();
                }
                return Ok(Some(frame));
            }
        }

        let mut data_ptr: *mut u8 = ptr::null_mut();
        let mut max_len = 0u32;
        let mut cur_len = 0u32;
        unsafe {
            buffer
                .Lock(&mut data_ptr, Some(&mut max_len), Some(&mut cur_len))
                .map_err(|e| HwdecError::BackendFailure(format!("IMFMediaBuffer::Lock: {e}")))?;
        }
        let stride_bytes = self.output_stride_bytes.max(if self.output_is_p010 {
            width * 2
        } else {
            width
        });
        let pooled = self.frame_pool.pop();
        let frame = unsafe {
            copy_raw_planes_to_p010(
                data_ptr,
                stride_bytes,
                width,
                height,
                height,
                self.output_is_p010,
                pts,
                self.hardware_accelerated,
                pooled,
            )
        };
        unsafe {
            let _ = buffer.Unlock();
        }
        Ok(Some(frame))
    }

    fn readback_d3d11_texture(
        &mut self,
        src_tex: &ID3D11Texture2D,
        subresource: u32,
        pts: i64,
    ) -> Result<P010Frame> {
        let device = self.d3d_device.as_ref().ok_or_else(|| {
            HwdecError::BackendFailure("missing D3D11 device for DXGI buffer readback".into())
        })?;
        let context = self.d3d_context.as_ref().ok_or_else(|| {
            HwdecError::BackendFailure("missing D3D11 context for DXGI buffer readback".into())
        })?;

        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe {
            src_tex.GetDesc(&mut src_desc);
        }

        let tex_w = src_desc.Width;
        let tex_h = src_desc.Height;
        let fmt = src_desc.Format;

        let need_new_staging =
            self.staging_desc != Some((tex_w, tex_h, fmt)) || self.staging_tex.is_none();
        if need_new_staging {
            let mut staging_desc = src_desc;
            staging_desc.ArraySize = 1;
            staging_desc.MipLevels = 1;
            staging_desc.BindFlags = 0;
            staging_desc.MiscFlags = 0;
            staging_desc.Usage = D3D11_USAGE_STAGING;
            staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;

            let mut staging: Option<ID3D11Texture2D> = None;
            unsafe {
                device
                    .CreateTexture2D(&staging_desc, None, Some(&mut staging))
                    .map_err(|e| {
                        HwdecError::BackendFailure(format!("CreateTexture2D staging failed: {e}"))
                    })?;
            }
            self.staging_tex = staging;
            self.staging_desc = Some((tex_w, tex_h, fmt));
        }

        let staging = self.staging_tex.as_ref().expect("staging texture ready");
        unsafe {
            context.CopySubresourceRegion(staging, 0, 0, 0, 0, src_tex, subresource, None);
        }

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            context
                .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .map_err(|e| {
                    HwdecError::BackendFailure(format!("D3D11 staging Map failed: {e}"))
                })?;
        }

        let is_p010 = fmt == DXGI_FORMAT_P010 || (fmt != DXGI_FORMAT_NV12 && self.output_is_p010);
        let vis_w = self.display_width.min(self.width).min(tex_w) as usize;
        let vis_h = self.display_height.min(self.height).min(tex_h) as usize;
        let pooled = self.frame_pool.pop();
        let frame = unsafe {
            copy_raw_planes_to_p010(
                mapped.pData as *const u8,
                mapped.RowPitch as usize,
                vis_w,
                vis_h,
                tex_h as usize,
                is_p010,
                pts,
                true,
                pooled,
            )
        };

        unsafe {
            context.Unmap(staging, 0);
        }
        Ok(frame)
    }
}

impl HwHevcDecoder for WindowsMfHevcDecoder {
    fn backend_name(&self) -> &str {
        &self.backend_label
    }

    fn is_hardware_accelerated(&self) -> bool {
        self.hardware_accelerated
    }

    fn push_access_unit(&mut self, hvcc_sample: &[u8], pts: i64) -> Result<Vec<P010Frame>> {
        self.annexb_scratch.clear();
        if !self.sent_param_sets {
            self.annexb_scratch
                .extend_from_slice(&self.params.to_annexb());
            self.sent_param_sets = true;
        }
        let before = self.annexb_scratch.len();
        hvcc_sample_to_annexb_into(
            hvcc_sample,
            self.params.nal_length_size,
            true,
            &mut self.annexb_scratch,
        );
        if self.annexb_scratch.len() == before {
            return Ok(Vec::new());
        }
        let annexb = self.annexb_scratch.as_slice();

        let sample: IMFSample = unsafe { MFCreateSample() }
            .map_err(|e| HwdecError::BackendFailure(format!("MFCreateSample: {e}")))?;
        let buffer: IMFMediaBuffer = unsafe { MFCreateMemoryBuffer(annexb.len() as u32) }
            .map_err(|e| HwdecError::BackendFailure(format!("MFCreateMemoryBuffer: {e}")))?;
        unsafe {
            let mut dst: *mut u8 = ptr::null_mut();
            buffer
                .Lock(&mut dst, None, None)
                .map_err(|e| HwdecError::BackendFailure(format!("Lock input buffer: {e}")))?;
            ptr::copy_nonoverlapping(annexb.as_ptr(), dst, annexb.len());
            buffer
                .Unlock()
                .map_err(|e| HwdecError::BackendFailure(format!("Unlock input buffer: {e}")))?;
            buffer
                .SetCurrentLength(annexb.len() as u32)
                .map_err(|e| HwdecError::BackendFailure(format!("SetCurrentLength: {e}")))?;
            sample
                .AddBuffer(&buffer)
                .map_err(|e| HwdecError::BackendFailure(format!("AddBuffer: {e}")))?;
            let _ = sample.SetSampleTime(pts);
        }

        let mut all_frames = Vec::new();
        loop {
            let hr = unsafe { self.mft.ProcessInput(0, &sample, 0) };
            match hr {
                Ok(()) => break,
                Err(e) if e.code() == MF_E_NOTACCEPTING => {
                    let mut drained = self.drain_available()?;
                    all_frames.append(&mut drained);
                }
                Err(e) => {
                    return Err(HwdecError::BackendFailure(format!(
                        "MFT ProcessInput failed: {e}"
                    )));
                }
            }
        }

        let mut drained = self.drain_available()?;
        all_frames.append(&mut drained);
        Ok(all_frames)
    }

    fn flush(&mut self) -> Result<Vec<P010Frame>> {
        unsafe {
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
            let _ = self.mft.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
        }
        self.drain_available()
    }

    fn recycle_frame(&mut self, frame: P010Frame) {
        if self.frame_pool.len() < 8 {
            self.frame_pool.push(frame);
        }
    }
}

impl Drop for WindowsMfHevcDecoder {
    fn drop(&mut self) {
        unsafe {
            let _ = MFShutdown();
        }
    }
}

fn activate_hevc_mft(input_info: &MFT_REGISTER_TYPE_INFO) -> Result<IMFTransform> {
    let flag_sets = [
        MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT | MFT_ENUM_FLAG_SORTANDFILTER,
        MFT_ENUM_FLAG_HARDWARE
            | MFT_ENUM_FLAG_ASYNCMFT
            | MFT_ENUM_FLAG_SYNCMFT
            | MFT_ENUM_FLAG_LOCALMFT
            | MFT_ENUM_FLAG_SORTANDFILTER,
    ];

    for flags in flag_sets {
        let mut count = 0u32;
        let mut activates: *mut Option<IMFActivate> = ptr::null_mut();
        let hr = unsafe {
            MFTEnumEx(
                MFT_CATEGORY_VIDEO_DECODER,
                flags,
                Some(input_info),
                None,
                &mut activates,
                &mut count,
            )
        };
        if hr.is_err() || activates.is_null() || count == 0 {
            continue;
        }

        let mut chosen: Option<IMFTransform> = None;
        unsafe {
            let slice = std::slice::from_raw_parts_mut(activates, count as usize);
            for slot in slice.iter_mut() {
                if let Some(act) = slot.take()
                    && chosen.is_none()
                    && let Ok(mft) = act.ActivateObject::<IMFTransform>()
                {
                    if let Ok(attrs) = mft.GetAttributes()
                        && attrs.GetUINT32(&MF_TRANSFORM_ASYNC).unwrap_or(0) != 0
                    {
                        let _ = attrs.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1);
                    }
                    chosen = Some(mft);
                }
            }
            CoTaskMemFree(Some(activates as *const c_void));
        }

        if let Some(mft) = chosen {
            return Ok(mft);
        }
    }

    Err(HwdecError::DecoderUnavailable(
        "no Windows Media Foundation HEVC decoder MFT found (install Microsoft HEVC Video Extensions)".into(),
    ))
}

fn create_d3d11_video_device() -> Result<(ID3D11Device, ID3D11DeviceContext, IMFDXGIDeviceManager)>
{
    let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
    let mut device: Option<ID3D11Device> = None;
    let mut context: Option<ID3D11DeviceContext> = None;

    unsafe {
        D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            None,
            D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&feature_levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
        .map_err(|e| HwdecError::BackendFailure(format!("D3D11CreateDevice: {e}")))?;
    }

    let device = device.ok_or_else(|| HwdecError::BackendFailure("D3D11 device null".into()))?;
    let context = context.ok_or_else(|| HwdecError::BackendFailure("D3D11 context null".into()))?;

    if let Ok(mt) = device.cast::<ID3D11Multithread>() {
        unsafe {
            let _ = mt.SetMultithreadProtected(true);
        }
    }

    let mut reset_token = 0u32;
    let mut manager: Option<IMFDXGIDeviceManager> = None;
    unsafe {
        MFCreateDXGIDeviceManager(&mut reset_token, &mut manager)
            .map_err(|e| HwdecError::BackendFailure(format!("MFCreateDXGIDeviceManager: {e}")))?;
    }
    let manager =
        manager.ok_or_else(|| HwdecError::BackendFailure("DXGI device manager null".into()))?;
    unsafe {
        manager
            .ResetDevice(&device, reset_token)
            .map_err(|e| HwdecError::BackendFailure(format!("ResetDevice: {e}")))?;
    }

    Ok((device, context, manager))
}

fn select_best_output_type(
    mft: &IMFTransform,
    fallback_w: u32,
    fallback_h: u32,
) -> Result<(bool, u32, u32, usize)> {
    let mut nv12_candidate: Option<IMFMediaType> = None;
    let mut p010_candidate: Option<IMFMediaType> = None;

    for idx in 0..64u32 {
        match unsafe { mft.GetOutputAvailableType(0, idx) } {
            Ok(mt) => {
                if let Ok(sub) = unsafe { mt.GetGUID(&MF_MT_SUBTYPE) } {
                    if sub == MFVideoFormat_P010 && p010_candidate.is_none() {
                        p010_candidate = Some(mt);
                        break;
                    } else if sub == MFVideoFormat_NV12 && nv12_candidate.is_none() {
                        nv12_candidate = Some(mt);
                    }
                }
            }
            Err(e) if e.code() == E_NOTIMPL => break,
            Err(_) => break,
        }
    }

    let (chosen, is_p010) = if let Some(mt) = p010_candidate {
        (mt, true)
    } else if let Some(mt) = nv12_candidate {
        (mt, false)
    } else {
        // Construct explicit P010 output type
        let mt: IMFMediaType = unsafe { MFCreateMediaType() }
            .map_err(|e| HwdecError::BackendFailure(format!("MFCreateMediaType out: {e}")))?;
        unsafe {
            let _ = mt.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video);
            let _ = mt.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_P010);
        }
        (mt, true)
    };

    unsafe {
        mft.SetOutputType(0, &chosen, 0)
            .map_err(|e| HwdecError::BackendFailure(format!("SetOutputType failed: {e}")))?;
    }

    let current = unsafe { mft.GetOutputCurrentType(0) }.unwrap_or(chosen);
    let size_u64 = unsafe { current.GetUINT64(&MF_MT_FRAME_SIZE).unwrap_or(0) };
    let w = if size_u64 != 0 {
        (size_u64 >> 32) as u32
    } else {
        fallback_w
    };
    let h = if size_u64 != 0 {
        (size_u64 & 0xffff_ffff) as u32
    } else {
        fallback_h
    };
    let subtype: GUID = unsafe {
        current
            .GetGUID(&MF_MT_SUBTYPE)
            .unwrap_or(MFVideoFormat_P010)
    };
    let actual_p010 = subtype == MFVideoFormat_P010 || (subtype != MFVideoFormat_NV12 && is_p010);
    let default_stride = unsafe { current.GetUINT32(&MF_MT_DEFAULT_STRIDE).unwrap_or(0) as i32 };
    let stride_bytes = if default_stride != 0 {
        default_stride.unsigned_abs() as usize
    } else if actual_p010 {
        w as usize * 2
    } else {
        w as usize
    };

    Ok((actual_p010, w, h, stride_bytes))
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_raw_planes_to_p010(
    base: *const u8,
    stride_bytes: usize,
    vis_w: usize,
    vis_h: usize,
    plane_h: usize,
    is_p010: bool,
    pts: i64,
    hardware_accelerated: bool,
    pooled: Option<P010Frame>,
) -> P010Frame {
    let uv_h = vis_h / 2;
    let y_count = vis_w * vis_h;
    let uv_count = vis_w * uv_h;

    let (mut y_plane, mut uv_plane) = if let Some(mut f) = pooled {
        f.y_plane.clear();
        f.uv_plane.clear();
        f.y_plane.reserve(y_count);
        f.uv_plane.reserve(uv_count);
        (f.y_plane, f.uv_plane)
    } else {
        (Vec::with_capacity(y_count), Vec::with_capacity(uv_count))
    };

    if is_p010 {
        let row_bytes = vis_w * 2;
        #[cfg(target_endian = "little")]
        {
            if stride_bytes == row_bytes {
                unsafe {
                    ptr::copy_nonoverlapping(base, y_plane.as_mut_ptr() as *mut u8, y_count * 2);
                    y_plane.set_len(y_count);
                    ptr::copy_nonoverlapping(
                        base.add(plane_h * stride_bytes),
                        uv_plane.as_mut_ptr() as *mut u8,
                        uv_count * 2,
                    );
                    uv_plane.set_len(uv_count);
                }
            } else {
                for r in 0..vis_h {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            base.add(r * stride_bytes),
                            y_plane.as_mut_ptr().add(r * vis_w) as *mut u8,
                            row_bytes,
                        );
                    }
                }
                unsafe { y_plane.set_len(y_count) };
                let uv_base = unsafe { base.add(plane_h * stride_bytes) };
                for r in 0..uv_h {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            uv_base.add(r * stride_bytes),
                            uv_plane.as_mut_ptr().add(r * vis_w) as *mut u8,
                            row_bytes,
                        );
                    }
                }
                unsafe { uv_plane.set_len(uv_count) };
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            y_plane.resize(y_count, 0);
            uv_plane.resize(uv_count, 0);
            for r in 0..vis_h {
                let row =
                    unsafe { std::slice::from_raw_parts(base.add(r * stride_bytes), row_bytes) };
                for (c, pair) in row.as_chunks::<2>().0.iter().enumerate() {
                    y_plane[r * vis_w + c] = u16::from_le_bytes(*pair);
                }
            }
            let uv_base = unsafe { base.add(plane_h * stride_bytes) };
            for r in 0..uv_h {
                let row =
                    unsafe { std::slice::from_raw_parts(uv_base.add(r * stride_bytes), row_bytes) };
                for (c, pair) in row.as_chunks::<2>().0.iter().enumerate() {
                    uv_plane[r * vis_w + c] = u16::from_le_bytes(*pair);
                }
            }
        }
    } else {
        // NV12 8-bit fallback -> expand to P010 top bits (u8 << 8)
        y_plane.resize(y_count, 0);
        uv_plane.resize(uv_count, 0);
        for r in 0..vis_h {
            let row = unsafe { std::slice::from_raw_parts(base.add(r * stride_bytes), vis_w) };
            let dst = &mut y_plane[r * vis_w..(r + 1) * vis_w];
            for (d, &b) in dst.iter_mut().zip(row) {
                *d = u16::from(b) << 8;
            }
        }
        let uv_base = unsafe { base.add(plane_h * stride_bytes) };
        for r in 0..uv_h {
            let row = unsafe { std::slice::from_raw_parts(uv_base.add(r * stride_bytes), vis_w) };
            let dst = &mut uv_plane[r * vis_w..(r + 1) * vis_w];
            for (d, &b) in dst.iter_mut().zip(row) {
                *d = u16::from(b) << 8;
            }
        }
    }

    P010Frame {
        width: vis_w as u32,
        height: vis_h as u32,
        pts,
        bit_depth: if is_p010 { 10 } else { 8 },
        hardware_accelerated,
        y_plane,
        y_stride_px: vis_w,
        uv_plane,
        uv_stride_px: vis_w,
    }
}
