//! macOS Apple VideoToolbox Hardware HEVC 10-bit (`P010` / `IOSurface`) Decoder.
//!
//! Links directly against Apple's built-in system frameworks (`CoreFoundation`,
//! `CoreMedia`, `CoreVideo`, `VideoToolbox`) with zero third-party or Homebrew
//! dependencies. Outputs native 10-bit bi-planar P010 (`420YpCbCr10BiPlanarFullRange`
//! for Dolby Vision Profile 5 or `VideoRange` for Profile 8).

use crate::{
    HevcDecoderConfig, HwHevcDecoder, HwdecCapabilities, HwdecError, P010Frame, Result,
    hvcc::{HevcParameterSets, strip_dovi_from_hvcc_sample},
};
use std::{ffi::c_void, ptr};

type OSStatus = i32;
type CFTypeRef = *const c_void;
type CFAllocatorRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFMutableDictionaryRef = *mut c_void;
type CFStringRef = *const c_void;
type CFNumberRef = *const c_void;
type CMFormatDescriptionRef = *const c_void;
type CMBlockBufferRef = *mut c_void;
type CMSampleBufferRef = *mut c_void;
type CVImageBufferRef = *mut c_void;
type CVPixelBufferRef = *mut c_void;
type VTDecompressionSessionRef = *mut c_void;

const K_CV_PIXEL_FORMAT_P010_VIDEO: u32 = u32::from_be_bytes(*b"x420");
const K_CV_PIXEL_FORMAT_P010_FULL: u32 = u32::from_be_bytes(*b"xf20");
const K_CF_NUMBER_SINT32_TYPE: i32 = 3;
const K_CV_PIXEL_BUFFER_LOCK_READONLY: u64 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CMTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CMSampleTimingInfo {
    duration: CMTime,
    presentation_time_stamp: CMTime,
    decode_time_stamp: CMTime,
}

#[repr(C)]
struct VTDecompressionOutputCallbackRecord {
    decompression_output_callback: extern "C" fn(
        decompression_output_ref_con: *mut c_void,
        source_frame_ref_con: *mut c_void,
        status: OSStatus,
        info_flags: u32,
        image_buffer: CVImageBufferRef,
        presentation_time_stamp: CMTime,
        presentation_duration: CMTime,
    ),
    decompression_output_ref_con: *mut c_void,
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFAllocatorDefault: CFAllocatorRef;
    static kCFAllocatorNull: CFAllocatorRef;
    static kCFBooleanTrue: CFTypeRef;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;

    fn CFRelease(cf: CFTypeRef);
    fn CFDictionaryCreateMutable(
        allocator: CFAllocatorRef,
        capacity: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFMutableDictionaryRef;
    fn CFDictionarySetValue(dict: CFMutableDictionaryRef, key: *const c_void, value: *const c_void);
    fn CFNumberCreate(
        allocator: CFAllocatorRef,
        the_type: i32,
        value_ptr: *const c_void,
    ) -> CFNumberRef;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: CFStringRef;
    static kCVPixelBufferIOSurfacePropertiesKey: CFStringRef;

    fn CVPixelBufferLockBaseAddress(pixel_buffer: CVPixelBufferRef, lock_flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(pixel_buffer: CVPixelBufferRef, unlock_flags: u64) -> i32;
    fn CVPixelBufferGetWidth(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetHeight(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetBaseAddressOfPlane(
        pixel_buffer: CVPixelBufferRef,
        plane_index: usize,
    ) -> *const u8;
    fn CVPixelBufferGetBytesPerRowOfPlane(
        pixel_buffer: CVPixelBufferRef,
        plane_index: usize,
    ) -> usize;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        allocator: CFAllocatorRef,
        parameter_set_count: usize,
        parameter_set_pointers: *const *const u8,
        parameter_set_sizes: *const usize,
        nal_unit_header_length: i32,
        extensions: CFDictionaryRef,
        format_description_out: *mut CMFormatDescriptionRef,
    ) -> OSStatus;

    fn CMBlockBufferCreateWithMemoryBlock(
        structure_allocator: CFAllocatorRef,
        memory_block: *mut c_void,
        block_length: usize,
        block_allocator: CFAllocatorRef,
        custom_block_source: *const c_void,
        offset_to_data: usize,
        data_length: usize,
        flags: u32,
        block_buffer_out: *mut CMBlockBufferRef,
    ) -> OSStatus;

    fn CMSampleBufferCreateReady(
        allocator: CFAllocatorRef,
        data_buffer: CMBlockBufferRef,
        format_description: CMFormatDescriptionRef,
        num_samples: isize,
        num_sample_timing_entries: isize,
        sample_timing_array: *const CMSampleTimingInfo,
        num_sample_size_entries: isize,
        sample_size_array: *const usize,
        sample_buffer_out: *mut CMSampleBufferRef,
    ) -> OSStatus;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    static kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: CFStringRef;

    fn VTIsHardwareDecodeSupported(codec_type: u32) -> bool;

    fn VTDecompressionSessionCreate(
        allocator: CFAllocatorRef,
        video_format_description: CMFormatDescriptionRef,
        video_decoder_specification: CFDictionaryRef,
        destination_image_buffer_attributes: CFDictionaryRef,
        output_callback: *const VTDecompressionOutputCallbackRecord,
        decompression_session_out: *mut VTDecompressionSessionRef,
    ) -> OSStatus;

    fn VTDecompressionSessionDecodeFrame(
        session: VTDecompressionSessionRef,
        sample_buffer: CMSampleBufferRef,
        decode_flags: u32,
        source_frame_ref_con: *mut c_void,
        info_flags_out: *mut u32,
    ) -> OSStatus;

    fn VTDecompressionSessionWaitForAsynchronousFrames(
        session: VTDecompressionSessionRef,
    ) -> OSStatus;

    fn VTDecompressionSessionInvalidate(session: VTDecompressionSessionRef);
}

pub fn probe() -> HwdecCapabilities {
    let hw = unsafe { VTIsHardwareDecodeSupported(u32::from_be_bytes(*b"hvc1")) };
    HwdecCapabilities {
        platform: "macos",
        backend: "Apple VideoToolbox (P010 IOSurface)".into(),
        hardware_available: hw,
        detail: if hw {
            "VideoToolbox HEVC 10-bit hardware decode supported".into()
        } else {
            "VideoToolbox HEVC software fallback active".into()
        },
    }
}

struct CallbackState {
    frames: Vec<P010Frame>,
    frame_pool: Vec<P010Frame>,
    hardware_accelerated: bool,
}

extern "C" fn vt_output_callback(
    ref_con: *mut c_void,
    _source_frame_ref_con: *mut c_void,
    status: OSStatus,
    _info_flags: u32,
    image_buffer: CVImageBufferRef,
    pts: CMTime,
    _duration: CMTime,
) {
    if status != 0 || image_buffer.is_null() || ref_con.is_null() {
        return;
    }
    let state = unsafe { &mut *(ref_con as *mut CallbackState) };
    let pb = image_buffer as CVPixelBufferRef;
    unsafe {
        if CVPixelBufferLockBaseAddress(pb, K_CV_PIXEL_BUFFER_LOCK_READONLY) != 0 {
            return;
        }
        let width = CVPixelBufferGetWidth(pb);
        let height = CVPixelBufferGetHeight(pb);
        let y_ptr = CVPixelBufferGetBaseAddressOfPlane(pb, 0);
        let y_stride_bytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
        let uv_ptr = CVPixelBufferGetBaseAddressOfPlane(pb, 1);
        let uv_stride_bytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);

        if !y_ptr.is_null() && !uv_ptr.is_null() && width >= 2 && height >= 2 {
            let uv_h = height / 2;
            let row_bytes = width * 2;
            let y_count = width * height;
            let uv_count = width * uv_h;
            let (mut y_plane, mut uv_plane) = if let Some(mut f) = state.frame_pool.pop() {
                f.y_plane.clear();
                f.uv_plane.clear();
                f.y_plane.reserve(y_count);
                f.uv_plane.reserve(uv_count);
                (f.y_plane, f.uv_plane)
            } else {
                (Vec::with_capacity(y_count), Vec::with_capacity(uv_count))
            };
            #[cfg(target_endian = "little")]
            {
                if y_stride_bytes == row_bytes {
                    ptr::copy_nonoverlapping(y_ptr, y_plane.as_mut_ptr() as *mut u8, y_count * 2);
                } else {
                    for r in 0..height {
                        ptr::copy_nonoverlapping(
                            y_ptr.add(r * y_stride_bytes),
                            y_plane.as_mut_ptr().add(r * width) as *mut u8,
                            row_bytes,
                        );
                    }
                }
                y_plane.set_len(y_count);
                if uv_stride_bytes == row_bytes {
                    ptr::copy_nonoverlapping(
                        uv_ptr,
                        uv_plane.as_mut_ptr() as *mut u8,
                        uv_count * 2,
                    );
                } else {
                    for r in 0..uv_h {
                        ptr::copy_nonoverlapping(
                            uv_ptr.add(r * uv_stride_bytes),
                            uv_plane.as_mut_ptr().add(r * width) as *mut u8,
                            row_bytes,
                        );
                    }
                }
                uv_plane.set_len(uv_count);
            }
            #[cfg(not(target_endian = "little"))]
            {
                y_plane.resize(y_count, 0);
                uv_plane.resize(uv_count, 0);
                for r in 0..height {
                    let row = std::slice::from_raw_parts(y_ptr.add(r * y_stride_bytes), row_bytes);
                    for (c, pair) in row.as_chunks::<2>().0.iter().enumerate() {
                        y_plane[r * width + c] = u16::from_le_bytes(*pair);
                    }
                }
                for r in 0..uv_h {
                    let row =
                        std::slice::from_raw_parts(uv_ptr.add(r * uv_stride_bytes), row_bytes);
                    for (c, pair) in row.as_chunks::<2>().0.iter().enumerate() {
                        uv_plane[r * width + c] = u16::from_le_bytes(*pair);
                    }
                }
            }
            state.frames.push(P010Frame {
                width: width as u32,
                height: height as u32,
                pts: pts.value,
                bit_depth: 10,
                hardware_accelerated: state.hardware_accelerated,
                y_plane,
                y_stride_px: width,
                uv_plane,
                uv_stride_px: width,
            });
        }
        CVPixelBufferUnlockBaseAddress(pb, K_CV_PIXEL_BUFFER_LOCK_READONLY);
    }
}

pub struct MacosVtHevcDecoder {
    session: VTDecompressionSessionRef,
    format_desc: CMFormatDescriptionRef,
    callback_state: Box<CallbackState>,
    nal_length_size: u8,
    hardware_accelerated: bool,
}

impl MacosVtHevcDecoder {
    pub fn new(config: HevcDecoderConfig) -> Result<Self> {
        let params = HevcParameterSets::parse_hvcc(&config.hvcc)?;
        let slices = params.all_slices();
        let ptrs: Vec<*const u8> = slices.iter().map(|s| s.as_ptr()).collect();
        let sizes: Vec<usize> = slices.iter().map(|s| s.len()).collect();

        let mut format_desc: CMFormatDescriptionRef = ptr::null();
        let status = unsafe {
            CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                kCFAllocatorDefault,
                ptrs.len(),
                ptrs.as_ptr(),
                sizes.as_ptr(),
                4,
                ptr::null(),
                &mut format_desc,
            )
        };
        if status != 0 || format_desc.is_null() {
            return Err(HwdecError::BackendFailure(format!(
                "CMVideoFormatDescriptionCreateFromHEVCParameterSets failed: OSStatus {status}"
            )));
        }

        let hw = unsafe { VTIsHardwareDecodeSupported(u32::from_be_bytes(*b"hvc1")) };
        let mut callback_state = Box::new(CallbackState {
            frames: Vec::new(),
            frame_pool: Vec::with_capacity(4),
            hardware_accelerated: hw,
        });

        let decoder_spec = unsafe {
            let dict = CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                1,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            CFDictionarySetValue(
                dict,
                kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder as *const c_void,
                kCFBooleanTrue,
            );
            dict
        };

        let pix_fmt: i32 = if config.full_range {
            K_CV_PIXEL_FORMAT_P010_FULL as i32
        } else {
            K_CV_PIXEL_FORMAT_P010_VIDEO as i32
        };

        let dest_attrs = unsafe {
            let dict = CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                2,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            let num = CFNumberCreate(
                kCFAllocatorDefault,
                K_CF_NUMBER_SINT32_TYPE,
                (&pix_fmt as *const i32) as *const c_void,
            );
            CFDictionarySetValue(
                dict,
                kCVPixelBufferPixelFormatTypeKey as *const c_void,
                num as *const c_void,
            );
            let empty_io = CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                0,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            CFDictionarySetValue(
                dict,
                kCVPixelBufferIOSurfacePropertiesKey as *const c_void,
                empty_io as *const c_void,
            );
            CFRelease(num);
            CFRelease(empty_io as CFTypeRef);
            dict
        };

        let cb = VTDecompressionOutputCallbackRecord {
            decompression_output_callback: vt_output_callback,
            decompression_output_ref_con: (&mut *callback_state as *mut CallbackState)
                as *mut c_void,
        };

        let mut session: VTDecompressionSessionRef = ptr::null_mut();
        let st = unsafe {
            VTDecompressionSessionCreate(
                kCFAllocatorDefault,
                format_desc,
                decoder_spec as CFDictionaryRef,
                dest_attrs as CFDictionaryRef,
                &cb,
                &mut session,
            )
        };
        unsafe {
            CFRelease(decoder_spec as CFTypeRef);
            CFRelease(dest_attrs as CFTypeRef);
        }
        if st != 0 || session.is_null() {
            unsafe { CFRelease(format_desc) };
            return Err(HwdecError::BackendFailure(format!(
                "VTDecompressionSessionCreate failed: OSStatus {st}"
            )));
        }

        Ok(Self {
            session,
            format_desc,
            callback_state,
            nal_length_size: params.nal_length_size,
            hardware_accelerated: hw,
        })
    }
}

impl HwHevcDecoder for MacosVtHevcDecoder {
    fn backend_name(&self) -> &str {
        if self.hardware_accelerated {
            "Apple VideoToolbox (Hardware P010)"
        } else {
            "Apple VideoToolbox (Software P010)"
        }
    }

    fn is_hardware_accelerated(&self) -> bool {
        self.hardware_accelerated
    }

    fn push_access_unit(&mut self, hvcc_sample: &[u8], pts: i64) -> Result<Vec<P010Frame>> {
        let mut clean = strip_dovi_from_hvcc_sample(hvcc_sample, self.nal_length_size);
        if clean.is_empty() {
            return Ok(Vec::new());
        }

        let mut block_buf: CMBlockBufferRef = ptr::null_mut();
        let st1 = unsafe {
            CMBlockBufferCreateWithMemoryBlock(
                kCFAllocatorDefault,
                clean.as_mut_ptr() as *mut c_void,
                clean.len(),
                kCFAllocatorNull,
                ptr::null(),
                0,
                clean.len(),
                0,
                &mut block_buf,
            )
        };
        if st1 != 0 || block_buf.is_null() {
            return Err(HwdecError::BackendFailure(format!(
                "CMBlockBufferCreateWithMemoryBlock failed: OSStatus {st1}"
            )));
        }

        let timing = CMSampleTimingInfo {
            duration: CMTime {
                value: 0,
                timescale: 0,
                flags: 0,
                epoch: 0,
            },
            presentation_time_stamp: CMTime {
                value: pts,
                timescale: 90_000,
                flags: 1,
                epoch: 0,
            },
            decode_time_stamp: CMTime {
                value: 0,
                timescale: 0,
                flags: 0,
                epoch: 0,
            },
        };
        let sample_size = clean.len();
        let mut sample_buf: CMSampleBufferRef = ptr::null_mut();
        let st2 = unsafe {
            CMSampleBufferCreateReady(
                kCFAllocatorDefault,
                block_buf,
                self.format_desc,
                1,
                1,
                &timing,
                1,
                &sample_size,
                &mut sample_buf,
            )
        };
        if st2 != 0 || sample_buf.is_null() {
            unsafe { CFRelease(block_buf as CFTypeRef) };
            return Err(HwdecError::BackendFailure(format!(
                "CMSampleBufferCreateReady failed: OSStatus {st2}"
            )));
        }

        let mut info_flags = 0u32;
        let st3 = unsafe {
            VTDecompressionSessionDecodeFrame(
                self.session,
                sample_buf,
                0, // synchronous decode so callback runs while `clean` is alive
                ptr::null_mut(),
                &mut info_flags,
            )
        };
        unsafe {
            CFRelease(sample_buf as CFTypeRef);
            CFRelease(block_buf as CFTypeRef);
        }
        if st3 != 0 {
            return Err(HwdecError::BackendFailure(format!(
                "VTDecompressionSessionDecodeFrame failed: OSStatus {st3}"
            )));
        }

        Ok(std::mem::take(&mut self.callback_state.frames))
    }

    fn flush(&mut self) -> Result<Vec<P010Frame>> {
        unsafe {
            let _ = VTDecompressionSessionWaitForAsynchronousFrames(self.session);
        }
        Ok(std::mem::take(&mut self.callback_state.frames))
    }

    fn recycle_frame(&mut self, frame: P010Frame) {
        if self.callback_state.frame_pool.len() < 8 {
            self.callback_state.frame_pool.push(frame);
        }
    }
}

impl Drop for MacosVtHevcDecoder {
    fn drop(&mut self) {
        unsafe {
            if !self.session.is_null() {
                VTDecompressionSessionInvalidate(self.session);
                CFRelease(self.session as CFTypeRef);
            }
            if !self.format_desc.is_null() {
                CFRelease(self.format_desc);
            }
        }
    }
}
