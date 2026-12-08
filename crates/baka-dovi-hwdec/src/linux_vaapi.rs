//! Linux Hardware HEVC 10-bit (`VA-API` / `NVDEC` / `Vulkan Video` -> `P010_10LE`) Decoder.
//!
//! Uses runtime dynamic loading (`dlopen`) with zero compile-time C library dependencies:
//! - Probes `/dev/dri/renderD*` + `libva.so.2` for Linux VA-API hardware decode readiness.
//! - Loads `libgstreamer-1.0.so.0` + `libgstapp-1.0.so.0` dynamically to drive native
//!   Linux hardware HEVC 10-bit decoders (`vah265dec`, `vaapih265dec`, `nvh265dec`,
//!   `vulkanh265dec`, or fallback `decodebin`) outputting exact `P010_10LE` frames.

use crate::{
    HevcDecoderConfig, HwHevcDecoder, HwdecCapabilities, HwdecError, P010Frame, Result,
    hvcc::{HevcParameterSets, hvcc_sample_to_annexb_into},
};
use std::{
    ffi::{CString, c_char, c_int, c_void},
    path::Path,
    ptr,
};

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

const GST_STATE_NULL: c_int = 1;
const GST_STATE_PLAYING: c_int = 4;
const GST_MAP_READ: c_int = 1;
const GST_MAP_WRITE: c_int = 2;

#[repr(C)]
struct GstMapInfo {
    memory: *mut c_void,
    flags: c_int,
    data: *mut u8,
    size: usize,
    maxsize: usize,
    user_data: [*mut c_void; 4],
    _gst_reserved: [*mut c_void; 4],
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

fn load_symbol<T>(handle: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name)
        .map_err(|_| HwdecError::BackendFailure(format!("invalid symbol name {name}")))?;
    let sym = unsafe { dlsym(handle, cname.as_ptr()) };
    if sym.is_null() {
        return Err(HwdecError::DecoderUnavailable(format!(
            "missing required Linux dynamic symbol `{name}`"
        )));
    }
    Ok(unsafe { std::mem::transmute_copy(&sym) })
}

struct GstApi {
    lib_gst: *mut c_void,
    lib_app: *mut c_void,
    gst_init_check:
        unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char, *mut *mut c_void) -> c_int,
    gst_parse_launch: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> *mut c_void,
    gst_bin_get_by_name: unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void,
    gst_element_set_state: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    gst_object_unref: unsafe extern "C" fn(*mut c_void),
    gst_buffer_new_allocate: unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> *mut c_void,
    gst_buffer_map: unsafe extern "C" fn(*mut c_void, *mut GstMapInfo, c_int) -> c_int,
    gst_buffer_unmap: unsafe extern "C" fn(*mut c_void, *mut GstMapInfo),
    gst_sample_get_buffer: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    gst_mini_object_unref: unsafe extern "C" fn(*mut c_void),
    gst_app_src_push_buffer: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    gst_app_src_end_of_stream: unsafe extern "C" fn(*mut c_void) -> c_int,
    gst_app_sink_try_pull_sample: unsafe extern "C" fn(*mut c_void, u64) -> *mut c_void,
}

impl GstApi {
    fn load() -> Result<Self> {
        let lib_gst_name = CString::new("libgstreamer-1.0.so.0").unwrap();
        let lib_app_name = CString::new("libgstapp-1.0.so.0").unwrap();

        let lib_gst = unsafe { dlopen(lib_gst_name.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if lib_gst.is_null() {
            return Err(HwdecError::DecoderUnavailable(
                "libgstreamer-1.0.so.0 not found (install gstreamer1.0-plugins-bad / gstreamer1.0-vaapi)".into(),
            ));
        }
        let lib_app = unsafe { dlopen(lib_app_name.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if lib_app.is_null() {
            unsafe { dlclose(lib_gst) };
            return Err(HwdecError::DecoderUnavailable(
                "libgstapp-1.0.so.0 not found (install gstreamer1.0-plugins-base)".into(),
            ));
        }

        let api = Self {
            lib_gst,
            lib_app,
            gst_init_check: load_symbol(lib_gst, "gst_init_check")?,
            gst_parse_launch: load_symbol(lib_gst, "gst_parse_launch")?,
            gst_bin_get_by_name: load_symbol(lib_gst, "gst_bin_get_by_name")?,
            gst_element_set_state: load_symbol(lib_gst, "gst_element_set_state")?,
            gst_object_unref: load_symbol(lib_gst, "gst_object_unref")?,
            gst_buffer_new_allocate: load_symbol(lib_gst, "gst_buffer_new_allocate")?,
            gst_buffer_map: load_symbol(lib_gst, "gst_buffer_map")?,
            gst_buffer_unmap: load_symbol(lib_gst, "gst_buffer_unmap")?,
            gst_sample_get_buffer: load_symbol(lib_gst, "gst_sample_get_buffer")?,
            gst_mini_object_unref: load_symbol(lib_gst, "gst_mini_object_unref")?,
            gst_app_src_push_buffer: load_symbol(lib_app, "gst_app_src_push_buffer")?,
            gst_app_src_end_of_stream: load_symbol(lib_app, "gst_app_src_end_of_stream")?,
            gst_app_sink_try_pull_sample: load_symbol(lib_app, "gst_app_sink_try_pull_sample")?,
        };

        let mut err: *mut c_void = ptr::null_mut();
        let ok = unsafe { (api.gst_init_check)(ptr::null_mut(), ptr::null_mut(), &mut err) };
        if ok == 0 {
            return Err(HwdecError::BackendFailure("gst_init_check failed".into()));
        }
        Ok(api)
    }
}

impl Drop for GstApi {
    fn drop(&mut self) {
        unsafe {
            if !self.lib_app.is_null() {
                dlclose(self.lib_app);
            }
            if !self.lib_gst.is_null() {
                dlclose(self.lib_gst);
            }
        }
    }
}

fn has_vaapi_render_node() -> bool {
    let libva = CString::new("libva.so.2").unwrap();
    let handle = unsafe { dlopen(libva.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
    let va_loaded = !handle.is_null();
    if va_loaded {
        unsafe { dlclose(handle) };
    }
    va_loaded && Path::new("/dev/dri/renderD128").exists()
}

pub fn probe() -> HwdecCapabilities {
    let va_ready = has_vaapi_render_node();
    let gst_ready = GstApi::load().is_ok();
    HwdecCapabilities {
        platform: "linux",
        backend: if va_ready {
            "Linux VA-API / GStreamer (P010_10LE)".into()
        } else {
            "Linux GStreamer HEVC (P010_10LE)".into()
        },
        hardware_available: va_ready && gst_ready,
        detail: format!(
            "libva+DRM renderD128={}, libgstreamer-1.0={}",
            if va_ready { "available" } else { "missing" },
            if gst_ready { "available" } else { "missing" }
        ),
    }
}

pub struct LinuxGstreamerVaapiDecoder {
    api: GstApi,
    pipeline: *mut c_void,
    appsrc: *mut c_void,
    appsink: *mut c_void,
    params: HevcParameterSets,
    width: u32,
    height: u32,
    sent_param_sets: bool,
    hardware_accelerated: bool,
    backend_label: String,
    annexb_scratch: Vec<u8>,
    frame_pool: Vec<P010Frame>,
}

impl LinuxGstreamerVaapiDecoder {
    pub fn new(config: HevcDecoderConfig) -> Result<Self> {
        let params = HevcParameterSets::parse_hvcc(&config.hvcc)?;
        let api = GstApi::load()?;

        // Prefer native Linux hardware HEVC 10-bit decoders in priority order,
        // falling back to decodebin if no hardware plugin is installed.
        let candidates = [
            ("vah265dec", true, "Linux VA-API (vah265dec P010)"),
            ("vaapih265dec", true, "Linux VA-API (vaapih265dec P010)"),
            ("nvh265dec", true, "Linux NVDEC (nvh265dec P010)"),
            (
                "vulkanh265dec",
                true,
                "Linux Vulkan Video (vulkanh265dec P010)",
            ),
            ("decodebin", false, "Linux GStreamer (decodebin P010)"),
        ];

        for (dec, is_hw, label) in candidates {
            let desc = format!(
                "appsrc name=src is-live=false format=time caps=video/x-h265,stream-format=byte-stream,alignment=au \
                 ! h265parse ! {dec} ! videoconvert \
                 ! video/x-raw,format=P010_10LE,width={},height={} \
                 ! appsink name=sink sync=false max-buffers=4 drop=false",
                config.width, config.height
            );
            let cdesc = CString::new(desc).unwrap();
            let mut err: *mut c_void = ptr::null_mut();
            let pipeline = unsafe { (api.gst_parse_launch)(cdesc.as_ptr(), &mut err) };
            if pipeline.is_null() {
                continue;
            }
            let src_name = CString::new("src").unwrap();
            let sink_name = CString::new("sink").unwrap();
            let appsrc = unsafe { (api.gst_bin_get_by_name)(pipeline, src_name.as_ptr()) };
            let appsink = unsafe { (api.gst_bin_get_by_name)(pipeline, sink_name.as_ptr()) };
            if appsrc.is_null() || appsink.is_null() {
                unsafe {
                    if !appsrc.is_null() {
                        (api.gst_object_unref)(appsrc);
                    }
                    if !appsink.is_null() {
                        (api.gst_object_unref)(appsink);
                    }
                    (api.gst_object_unref)(pipeline);
                }
                continue;
            }
            let state_ret = unsafe { (api.gst_element_set_state)(pipeline, GST_STATE_PLAYING) };
            if state_ret == 0 {
                unsafe {
                    (api.gst_element_set_state)(pipeline, GST_STATE_NULL);
                    (api.gst_object_unref)(appsrc);
                    (api.gst_object_unref)(appsink);
                    (api.gst_object_unref)(pipeline);
                }
                continue;
            }

            return Ok(Self {
                api,
                pipeline,
                appsrc,
                appsink,
                params,
                width: config.width,
                height: config.height,
                sent_param_sets: false,
                hardware_accelerated: is_hw,
                backend_label: label.to_string(),
                annexb_scratch: Vec::with_capacity(256 * 1024),
                frame_pool: Vec::with_capacity(4),
            });
        }

        Err(HwdecError::DecoderUnavailable(
            "failed to create any Linux GStreamer HEVC 10-bit pipeline (install gstreamer1.0-vaapi or gstreamer1.0-plugins-bad)".into(),
        ))
    }

    fn pull_samples(&mut self, timeout_ns: u64, pts: i64) -> Vec<P010Frame> {
        let mut out = Vec::new();
        let w = self.width as usize;
        let h = self.height as usize;
        let y_bytes = w * h * 2;
        let uv_bytes = w * (h / 2) * 2;

        loop {
            let sample =
                unsafe { (self.api.gst_app_sink_try_pull_sample)(self.appsink, timeout_ns) };
            if sample.is_null() {
                break;
            }
            let buffer = unsafe { (self.api.gst_sample_get_buffer)(sample) };
            if !buffer.is_null() {
                let mut map = GstMapInfo {
                    memory: ptr::null_mut(),
                    flags: 0,
                    data: ptr::null_mut(),
                    size: 0,
                    maxsize: 0,
                    user_data: [ptr::null_mut(); 4],
                    _gst_reserved: [ptr::null_mut(); 4],
                };
                if unsafe { (self.api.gst_buffer_map)(buffer, &mut map, GST_MAP_READ) } != 0 {
                    if !map.data.is_null() && map.size >= y_bytes + uv_bytes {
                        let y_count = w * h;
                        let uv_count = w * (h / 2);
                        let (mut y_plane, mut uv_plane) = if let Some(mut f) = self.frame_pool.pop()
                        {
                            f.y_plane.clear();
                            f.uv_plane.clear();
                            f.y_plane.reserve(y_count);
                            f.uv_plane.reserve(uv_count);
                            (f.y_plane, f.uv_plane)
                        } else {
                            (Vec::with_capacity(y_count), Vec::with_capacity(uv_count))
                        };
                        #[cfg(target_endian = "little")]
                        unsafe {
                            ptr::copy_nonoverlapping(
                                map.data,
                                y_plane.as_mut_ptr() as *mut u8,
                                y_bytes,
                            );
                            y_plane.set_len(y_count);
                            ptr::copy_nonoverlapping(
                                map.data.add(y_bytes),
                                uv_plane.as_mut_ptr() as *mut u8,
                                uv_bytes,
                            );
                            uv_plane.set_len(uv_count);
                        }
                        #[cfg(not(target_endian = "little"))]
                        {
                            y_plane.resize(y_count, 0);
                            uv_plane.resize(uv_count, 0);
                            let raw =
                                unsafe { std::slice::from_raw_parts(map.data, y_bytes + uv_bytes) };
                            for (i, pair) in raw[..y_bytes].as_chunks::<2>().0.iter().enumerate() {
                                y_plane[i] = u16::from_le_bytes(*pair);
                            }
                            for (i, pair) in raw[y_bytes..y_bytes + uv_bytes]
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .enumerate()
                            {
                                uv_plane[i] = u16::from_le_bytes(*pair);
                            }
                        }
                        out.push(P010Frame {
                            width: self.width,
                            height: self.height,
                            pts,
                            bit_depth: 10,
                            hardware_accelerated: self.hardware_accelerated,
                            y_plane,
                            y_stride_px: w,
                            uv_plane,
                            uv_stride_px: w,
                        });
                    }
                    unsafe { (self.api.gst_buffer_unmap)(buffer, &mut map) };
                }
            }
            unsafe { (self.api.gst_mini_object_unref)(sample) };
            // Subsequent pulls in same batch are non-blocking
            if timeout_ns > 0 {
                let next = unsafe { (self.api.gst_app_sink_try_pull_sample)(self.appsink, 0) };
                if next.is_null() {
                    break;
                }
                unsafe { (self.api.gst_mini_object_unref)(next) };
            }
        }
        out
    }
}

impl HwHevcDecoder for LinuxGstreamerVaapiDecoder {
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

        let buf = unsafe {
            (self.api.gst_buffer_new_allocate)(ptr::null_mut(), annexb.len(), ptr::null_mut())
        };
        if buf.is_null() {
            return Err(HwdecError::BackendFailure(
                "gst_buffer_new_allocate returned null".into(),
            ));
        }
        let mut map = GstMapInfo {
            memory: ptr::null_mut(),
            flags: 0,
            data: ptr::null_mut(),
            size: 0,
            maxsize: 0,
            user_data: [ptr::null_mut(); 4],
            _gst_reserved: [ptr::null_mut(); 4],
        };
        if unsafe { (self.api.gst_buffer_map)(buf, &mut map, GST_MAP_WRITE) } == 0 {
            unsafe { (self.api.gst_mini_object_unref)(buf) };
            return Err(HwdecError::BackendFailure(
                "gst_buffer_map(WRITE) failed".into(),
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(annexb.as_ptr(), map.data, annexb.len());
            (self.api.gst_buffer_unmap)(buf, &mut map);
            let _ = (self.api.gst_app_src_push_buffer)(self.appsrc, buf);
        }

        Ok(self.pull_samples(5_000_000, pts))
    }

    fn flush(&mut self) -> Result<Vec<P010Frame>> {
        unsafe {
            let _ = (self.api.gst_app_src_end_of_stream)(self.appsrc);
        }
        Ok(self.pull_samples(250_000_000, 0))
    }

    fn recycle_frame(&mut self, frame: P010Frame) {
        if self.frame_pool.len() < 8 {
            self.frame_pool.push(frame);
        }
    }
}

impl Drop for LinuxGstreamerVaapiDecoder {
    fn drop(&mut self) {
        unsafe {
            if !self.pipeline.is_null() {
                (self.api.gst_element_set_state)(self.pipeline, GST_STATE_NULL);
            }
            if !self.appsrc.is_null() {
                (self.api.gst_object_unref)(self.appsrc);
            }
            if !self.appsink.is_null() {
                (self.api.gst_object_unref)(self.appsink);
            }
            if !self.pipeline.is_null() {
                (self.api.gst_object_unref)(self.pipeline);
            }
        }
    }
}
