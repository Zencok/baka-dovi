//! Cross-platform OS-native hardware HEVC 10-bit (`P010`) decoder abstraction.
//!
//! Backends:
//! - Windows: Media Foundation (`IMFTransform` HEVC) + Direct3D 11 (`IMFDXGIDeviceManager` / D3D11VA)
//! - macOS: Apple `VideoToolbox` (`VTDecompressionSession`) + `CoreVideo` (`CVPixelBuffer` P010)
//! - Linux: Dynamic `dlopen` GStreamer VA-API / NVDEC / Vulkan Video (`P010_10LE`) + `libva` probe

pub mod hvcc;

#[cfg(target_os = "windows")]
pub mod windows_mf;

#[cfg(target_os = "macos")]
pub mod macos_vt;

#[cfg(target_os = "linux")]
pub mod linux_vaapi;

use std::fmt;

/// Decoded 10-bit bi-planar P010 video frame (`Y` + interleaved `UV`).
///
/// Each 10-bit sample resides in the upper 10 bits of a little-endian `u16` (`sample10 << 6`),
/// matching `DXGI_FORMAT_P010`, Apple `420YpCbCr10BiPlanar`, and Linux `VA_FOURCC_P010`.
#[derive(Debug, Clone)]
pub struct P010Frame {
    pub width: u32,
    pub height: u32,
    pub pts: i64,
    pub bit_depth: u8,
    pub hardware_accelerated: bool,
    pub y_plane: Vec<u16>,
    pub y_stride_px: usize,
    pub uv_plane: Vec<u16>,
    pub uv_stride_px: usize,
}

/// Configuration for initializing an OS-native HEVC 10-bit decoder.
#[derive(Debug, Clone)]
pub struct HevcDecoderConfig {
    pub width: u32,
    pub height: u32,
    pub hvcc: Vec<u8>,
    pub nal_length_size: u8,
    /// `true` for Dolby Vision Profile 5 full-range `IPTPQc2`, `false` for limited-range Profile 8.
    pub full_range: bool,
}

/// Summary of the active platform hardware decoder backend.
#[derive(Debug, Clone)]
pub struct HwdecCapabilities {
    pub platform: &'static str,
    pub backend: String,
    pub hardware_available: bool,
    pub detail: String,
}

#[derive(Debug)]
pub enum HwdecError {
    InvalidHvcc(String),
    DecoderUnavailable(String),
    BackendFailure(String),
}

impl fmt::Display for HwdecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHvcc(msg) => write!(f, "invalid HEVC hvcC configuration: {msg}"),
            Self::DecoderUnavailable(msg) => write!(f, "native HEVC decoder unavailable: {msg}"),
            Self::BackendFailure(msg) => write!(f, "hardware HEVC decode error: {msg}"),
        }
    }
}

impl std::error::Error for HwdecError {}

pub type Result<T> = std::result::Result<T, HwdecError>;

/// Unified cross-platform hardware HEVC 10-bit decoder trait.
pub trait HwHevcDecoder {
    /// Human-readable backend description (e.g. `"Windows Media Foundation (D3D11VA P010)"`).
    fn backend_name(&self) -> &str;

    /// Whether GPU hardware acceleration is active on this session.
    fn is_hardware_accelerated(&self) -> bool;

    /// Feed one HVCC length-prefixed HEVC access unit and collect any ready P010 frames.
    fn push_access_unit(&mut self, hvcc_sample: &[u8], pts: i64) -> Result<Vec<P010Frame>>;

    /// Drain remaining buffered frames at end-of-stream.
    fn flush(&mut self) -> Result<Vec<P010Frame>>;

    /// Return a consumed [`P010Frame`] to the decoder's internal buffer pool so subsequent
    /// decoded frames reuse physical memory without OS `VirtualAlloc`/`mmap` page faults.
    fn recycle_frame(&mut self, _frame: P010Frame) {}
}

/// Probe native hardware HEVC 10-bit decoding capabilities on the current OS.
pub fn probe_capabilities() -> HwdecCapabilities {
    #[cfg(target_os = "windows")]
    {
        windows_mf::probe()
    }
    #[cfg(target_os = "macos")]
    {
        macos_vt::probe()
    }
    #[cfg(target_os = "linux")]
    {
        linux_vaapi::probe()
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        HwdecCapabilities {
            platform: std::env::consts::OS,
            backend: "unsupported".into(),
            hardware_available: false,
            detail: "no native HEVC hardware decoder backend implemented for this OS".into(),
        }
    }
}

/// Open the best available OS-native hardware HEVC 10-bit decoder.
pub fn open_native_hevc_decoder(config: HevcDecoderConfig) -> Result<Box<dyn HwHevcDecoder>> {
    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(windows_mf::WindowsMfHevcDecoder::new(config)?))
    }
    #[cfg(target_os = "macos")]
    {
        Ok(Box::new(macos_vt::MacosVtHevcDecoder::new(config)?))
    }
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux_vaapi::LinuxGstreamerVaapiDecoder::new(
            config,
        )?))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        let _ = config;
        Err(HwdecError::DecoderUnavailable(
            "unsupported operating system for native HEVC hardware decoding".into(),
        ))
    }
}
