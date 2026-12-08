//! Production CLI for inspecting, extracting, benchmarking, and generating GPU
//! WGSL shaders for Dolby Vision MP4/HEVC streams.

#![forbid(unsafe_code)]

mod png;

use baka_dovi_container::DoviTrack;
use baka_dovi_core::{
    DOVI_RENDER_WGSL, DoviGpuUniforms, DoviPipeline, MappingCurve, OutputTarget, pq12_to_nits,
};
use baka_dovi_gpu::{DoviGpuRenderer, P010FrameView};
use baka_dovi_hwdec::{HevcDecoderConfig, open_native_hevc_decoder, probe_capabilities};
use std::{collections::HashMap, env, fs, path::Path, process, time::Instant};

fn usage() {
    eprintln!(
        "baka-dovi {}\n\n\
         USAGE:\n\
         \x20 baka-dovi inspect <input.mp4>               Inspect container, dvcC, and first RPU\n\
         \x20 baka-dovi rpu <input.mp4> [limit]           Parse & CRC-verify RPU frames\n\
         \x20 baka-dovi extract-rpu <input.mp4> <out.bin> Extract Annex-B NAL_UNSPEC62 RPU stream\n\
         \x20 baka-dovi eval <input.mp4> [sdr|hdr10]      Evaluate reshaping + BT.2390 color on sample pixels\n\
         \x20 baka-dovi gpu-info                          Probe wgpu GPU adapter & OS native HEVC hwdec\n\
         \x20 baka-dovi render <in.mp4> <out.png> [n] [sdr|hdr10|raw]\n\
         \x20                                             Hardware-decode HEVC P010 + GPU render frame #n to PNG\n\
         \x20 baka-dovi shader-dump [output.wgsl]         Emit production wgpu WGSL Dolby Vision shader\n\
         \x20 baka-dovi bench <input.mp4> [iterations]    Benchmark CPU RPU parsing + GPU uniform packing\n\
         \x20 baka-dovi bench-gpu <input.mp4> [iters]     Benchmark HW HEVC P010 decode + live wgpu GPU render",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(2);
    }

    let result = match args[1].as_str() {
        "inspect" => cmd_inspect(args.get(2).map(String::as_str)),
        "rpu" => cmd_rpu(
            args.get(2).map(String::as_str),
            args.get(3).and_then(|s| s.parse::<usize>().ok()),
        ),
        "extract-rpu" => cmd_extract_rpu(
            args.get(2).map(String::as_str),
            args.get(3).map(String::as_str),
        ),
        "eval" => cmd_eval(
            args.get(2).map(String::as_str),
            args.get(3).map(String::as_str),
        ),
        "gpu-info" => cmd_gpu_info(),
        "render" => cmd_render(
            args.get(2).map(String::as_str),
            args.get(3).map(String::as_str),
            args.get(4)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0),
            args.get(5).map(String::as_str),
        ),
        "shader-dump" => cmd_shader_dump(args.get(2).map(String::as_str)),
        "bench" => cmd_bench(
            args.get(2).map(String::as_str),
            args.get(3)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(50),
        ),
        "bench-gpu" => cmd_bench_gpu(
            args.get(2).map(String::as_str),
            args.get(3)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(200),
        ),
        "-h" | "--help" | "help" => {
            usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn cmd_inspect(input: Option<&str>) -> Result<(), String> {
    let path = input.ok_or("missing <input.mp4>")?;
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let track = DoviTrack::parse(&bytes).map_err(|e| e.to_string())?;
    let resident = track.resident_sample_count(&bytes);

    println!("File:             {path} ({} bytes)", bytes.len());
    println!(
        "Video Track:      {} ({}x{}, {} samples indexed, {} resident)",
        track.sample_entry_fourcc,
        track.width,
        track.height,
        track.samples.len(),
        resident
    );
    if let Some(fps) = track.average_fps() {
        let secs = track.duration as f64 / track.timescale.max(1) as f64;
        println!(
            "Duration / FPS:   {secs:.2}s @ {fps:.3} fps (timescale {})",
            track.timescale
        );
    }
    println!(
        "HEVC NAL Length:  {} bytes (hvcC {} bytes)",
        track.nal_length_size,
        track.hvcc_bytes.len()
    );

    if let Some(cfg) = track.dovi_config {
        println!(
            "Dolby Vision:     {} — {}",
            cfg.codec_string(&track.sample_entry_fourcc),
            cfg.profile_description()
        );
        println!(
            "  Version:        {}.{} | Profile: {} | Level: {} | BL Compat ID: {}",
            cfg.dv_version_major,
            cfg.dv_version_minor,
            cfg.dv_profile,
            cfg.dv_level,
            cfg.dv_bl_signal_compatibility_id
        );
        println!(
            "  Flags:          BL={} EL={} RPU={}",
            cfg.bl_present_flag, cfg.el_present_flag, cfg.rpu_present_flag
        );
    } else {
        println!("Dolby Vision:     no dvcC/dvvC configuration record found");
    }

    for audio in &track.companion_audio {
        println!(
            "Companion Audio:  {} ({} samples, timescale {})",
            audio.codec_fourcc, audio.sample_count, audio.timescale
        );
    }

    // Parse first resident RPU
    let mut pipeline = DoviPipeline::new();
    for sample in track.samples.iter().take(resident) {
        let rpus = track.extract_sample_rpus(&bytes, sample);
        if let Some(raw_rpu) = rpus.first() {
            let rpu = pipeline.push_rpu_nalu(raw_rpu).map_err(|e| e.to_string())?;
            println!("\nFirst RPU (frame #{}):", sample.index);
            println!(
                "  Profile:        {} | BL/EL/VDR bits: {}/{}/{} | FullRange={} | CRC32=0x{:08x} (verified={})",
                rpu.dovi_profile,
                rpu.header.bl_bit_depth(),
                rpu.header.el_bit_depth(),
                rpu.header.vdr_bit_depth(),
                rpu.header.bl_video_full_range_flag,
                rpu.crc32,
                rpu.crc32_verified
            );
            if let Some(ref map) = rpu.mapping {
                for (c, comp) in map.components.iter().enumerate() {
                    let kinds: Vec<String> = comp
                        .curves()
                        .iter()
                        .map(|cv| match cv {
                            MappingCurve::Poly { order, .. } => format!("Poly(ord={order})"),
                            MappingCurve::Mmr { order, .. } => format!("MMR(ord={order})"),
                        })
                        .collect();
                    println!(
                        "  Channel {c} Map:  {} pieces [{}]",
                        comp.curves().len(),
                        kinds.join(", ")
                    );
                }
            }
            if let Some(ref dm) = rpu.dm_data {
                println!(
                    "  DM Signal CS:   {} (0=YCbCr, 1=RGB, 2=IPTPQc2) | EOTF={} | ExtBlocks={}",
                    dm.signal_color_space,
                    dm.signal_eotf,
                    dm.ext_blocks.len()
                );
                if let Some(l1) = dm.level1() {
                    println!(
                        "  Level 1 Scene:  min={:.4} nits (pq {}) | avg={:.2} nits (pq {}) | max={:.2} nits (pq {})",
                        pq12_to_nits(l1.min_pq),
                        l1.min_pq,
                        pq12_to_nits(l1.avg_pq),
                        l1.avg_pq,
                        pq12_to_nits(l1.max_pq),
                        l1.max_pq,
                    );
                }
                if let Some(l5) = dm.level5() {
                    println!(
                        "  Level 5 Crop:   L={} R={} T={} B={}",
                        l5.active_area_left_offset,
                        l5.active_area_right_offset,
                        l5.active_area_top_offset,
                        l5.active_area_bottom_offset
                    );
                }
                if let Some(l6) = dm.level6() {
                    println!(
                        "  Level 6 Static: MaxDML={} MinDML={} MaxCLL={} MaxFALL={}",
                        l6.max_display_mastering_luminance,
                        l6.min_display_mastering_luminance,
                        l6.max_content_light_level,
                        l6.max_frame_average_light_level
                    );
                }
                if let Some(l254) = dm.level254() {
                    println!(
                        "  CM Version:     DM v2.x / CM v4.0 (mode={}, version_index={})",
                        l254.dm_mode, l254.dm_version_index
                    );
                }
            }
            break;
        }
    }

    Ok(())
}

fn cmd_rpu(input: Option<&str>, limit: Option<usize>) -> Result<(), String> {
    let path = input.ok_or("missing <input.mp4>")?;
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let track = DoviTrack::parse(&bytes).map_err(|e| e.to_string())?;
    let resident = track.resident_sample_count(&bytes);
    let max_frames = limit.unwrap_or(resident).min(resident);

    let mut pipeline = DoviPipeline::new();
    let mut parsed_count = 0usize;
    let mut crc_ok = 0usize;

    for sample in track.samples.iter().take(max_frames) {
        for raw_rpu in track.extract_sample_rpus(&bytes, sample) {
            let rpu = pipeline
                .push_rpu_nalu(raw_rpu)
                .map_err(|e| format!("frame {} RPU parse failed: {e}", sample.index))?;
            parsed_count += 1;
            if rpu.crc32_verified {
                crc_ok += 1;
            }
            let l1_str = rpu
                .dm_data
                .as_ref()
                .and_then(|d| d.level1())
                .map(|l1| format!("L1(min={},avg={},max={})", l1.min_pq, l1.avg_pq, l1.max_pq))
                .unwrap_or_else(|| "L1(none)".into());
            println!(
                "frame={:05} pts={:8} profile={} crc=0x{:08x} reuse={} {}",
                sample.index,
                sample.pts,
                rpu.dovi_profile,
                rpu.crc32,
                rpu.header.use_prev_vdr_rpu_flag,
                l1_str
            );
        }
    }

    println!(
        "\nSummary: parsed {parsed_count} RPU frames across {max_frames} resident samples ({crc_ok}/{parsed_count} CRC-32 verified)."
    );
    Ok(())
}

fn cmd_extract_rpu(input: Option<&str>, output: Option<&str>) -> Result<(), String> {
    let in_path = input.ok_or("missing <input.mp4>")?;
    let out_path = output.ok_or("missing <out.bin>")?;
    if Path::new(out_path).exists() {
        return Err(format!("refusing to overwrite existing file {out_path}"));
    }
    let bytes = fs::read(in_path).map_err(|e| format!("failed to read {in_path}: {e}"))?;
    let track = DoviTrack::parse(&bytes).map_err(|e| e.to_string())?;
    let resident = track.resident_sample_count(&bytes);

    let mut out = Vec::new();
    let mut count = 0usize;
    for sample in track.samples.iter().take(resident) {
        for raw_rpu in track.extract_sample_rpus(&bytes, sample) {
            out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x7c, 0x01]);
            out.extend_from_slice(raw_rpu);
            count += 1;
        }
    }
    fs::write(out_path, &out).map_err(|e| format!("failed to write {out_path}: {e}"))?;
    println!(
        "Extracted {count} NAL_UNSPEC62 RPU units ({} bytes) to {out_path}",
        out.len()
    );
    Ok(())
}

fn cmd_eval(input: Option<&str>, mode: Option<&str>) -> Result<(), String> {
    let path = input.ok_or("missing <input.mp4>")?;
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let track = DoviTrack::parse(&bytes).map_err(|e| e.to_string())?;
    let resident = track.resident_sample_count(&bytes);
    let target = match mode.unwrap_or("sdr") {
        "hdr10" => OutputTarget::Hdr10Bt2020 { peak_nits: 1000.0 },
        "linear" => OutputTarget::LinearBt2020,
        _ => OutputTarget::SdrBt709 { peak_nits: 203.0 },
    };

    let mut pipeline = DoviPipeline::new();
    for sample in track.samples.iter().take(resident) {
        if let Some(raw_rpu) = track.extract_sample_rpus(&bytes, sample).first() {
            pipeline.push_rpu_nalu(raw_rpu).map_err(|e| e.to_string())?;
            break;
        }
    }
    let uniforms = pipeline
        .build_gpu_uniforms(target)
        .ok_or("no RPU found in input")?;
    println!(
        "GPU uniform payload ready: {} floats ({} bytes), target={target:?}",
        uniforms.floats.len(),
        uniforms.to_le_bytes().len()
    );
    for (label, ycbcr) in [
        ("Black", [0.0625, 0.5, 0.5]),
        ("Mid-Grey", [0.5, 0.5, 0.5]),
        ("Highlight", [0.85, 0.5, 0.5]),
        ("Chroma-A", [0.5, 0.35, 0.65]),
    ] {
        let rgb = pipeline.render_pixel(ycbcr, target).unwrap();
        println!(
            "  {label:<10} YCbCr({:.3},{:.3},{:.3}) -> RGB({:.4}, {:.4}, {:.4})",
            ycbcr[0], ycbcr[1], ycbcr[2], rgb[0], rgb[1], rgb[2]
        );
    }
    Ok(())
}

fn cmd_shader_dump(output: Option<&str>) -> Result<(), String> {
    if let Some(out_path) = output {
        fs::write(out_path, DOVI_RENDER_WGSL)
            .map_err(|e| format!("failed to write {out_path}: {e}"))?;
        println!(
            "Wrote WGSL shader ({} bytes) to {out_path}",
            DOVI_RENDER_WGSL.len()
        );
    } else {
        print!("{DOVI_RENDER_WGSL}");
    }
    Ok(())
}

fn cmd_bench(input: Option<&str>, iterations: usize) -> Result<(), String> {
    let path = input.ok_or("missing <input.mp4>")?;
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let track = DoviTrack::parse(&bytes).map_err(|e| e.to_string())?;
    let resident = track.resident_sample_count(&bytes);

    let rpu_packets: Vec<&[u8]> = track
        .samples
        .iter()
        .take(resident)
        .flat_map(|s| track.extract_sample_rpus(&bytes, s))
        .collect();
    if rpu_packets.is_empty() {
        return Err("no RPU packets found in resident samples".into());
    }

    let start = Instant::now();
    let mut pipeline = DoviPipeline::new();
    let mut total_frames = 0usize;
    let target = OutputTarget::SdrBt709 { peak_nits: 203.0 };

    for _ in 0..iterations {
        for pkt in &rpu_packets {
            let _ = pipeline.push_rpu_nalu(pkt).map_err(|e| e.to_string())?;
            let _u = pipeline.gpu_uniforms_ref(target);
            total_frames += 1;
        }
    }
    let elapsed = start.elapsed();
    let fps = total_frames as f64 / elapsed.as_secs_f64();
    let us_per_frame = (elapsed.as_secs_f64() * 1_000_000.0) / total_frames as f64;
    println!(
        "Full Metadata Path: {total_frames} frames ({} unique x {iterations} iters) in {:.2} ms -> {:.2} us/frame ({:.0} frames/sec)",
        rpu_packets.len(),
        elapsed.as_secs_f64() * 1000.0,
        us_per_frame,
        fps
    );

    // Zero-heap-allocation real-time playback hot path
    let start_fast = Instant::now();
    let mut fast_pipe = DoviPipeline::new();
    let mut fast_frames = 0usize;
    for _ in 0..iterations {
        for pkt in &rpu_packets {
            let _crc = fast_pipe
                .ingest_rpu_nalu_fast(pkt)
                .map_err(|e| e.to_string())?;
            let _u = fast_pipe.gpu_uniforms_ref(target);
            fast_frames += 1;
        }
    }
    let elapsed_fast = start_fast.elapsed();
    let fps_fast = fast_frames as f64 / elapsed_fast.as_secs_f64();
    let us_fast = (elapsed_fast.as_secs_f64() * 1_000_000.0) / fast_frames as f64;
    println!(
        "Zero-Alloc Path:    {fast_frames} frames ({} unique x {iterations} iters) in {:.2} ms -> {:.2} us/frame ({:.0} frames/sec)",
        rpu_packets.len(),
        elapsed_fast.as_secs_f64() * 1000.0,
        us_fast,
        fps_fast
    );
    Ok(())
}

fn cmd_gpu_info() -> Result<(), String> {
    let hw = probe_capabilities();
    println!("OS Hardware HEVC Decoder:");
    println!("  Platform:       {}", hw.platform);
    println!("  Backend:        {}", hw.backend);
    println!("  HW Accel Ready: {}", hw.hardware_available);
    println!("  Detail:         {}", hw.detail);

    println!("\nwgpu GPU Renderer:");
    match DoviGpuRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm) {
        Ok(renderer) => {
            let info = renderer.adapter_info();
            println!("  Adapter:        {}", info.name);
            println!("  Backend:        {}", info.backend);
            println!("  Device Type:    {}", info.device_type);
            println!(
                "  Native P010:    {} (R16Unorm+Rg16Unorm)",
                info.native_p010_unorm
            );
        }
        Err(err) => {
            println!("  Status:         unavailable ({err})");
        }
    }
    Ok(())
}

fn cmd_render(
    input: Option<&str>,
    output: Option<&str>,
    frame_index: usize,
    mode: Option<&str>,
) -> Result<(), String> {
    let in_path = input.ok_or("missing <input.mp4>")?;
    let out_path = output.ok_or("missing <output.png>")?;
    let mode_str = mode.unwrap_or("sdr");
    let target = match mode_str {
        "hdr10" => OutputTarget::Hdr10Bt2020 { peak_nits: 1000.0 },
        "linear" => OutputTarget::LinearBt2020,
        _ => OutputTarget::SdrBt709 { peak_nits: 203.0 },
    };

    let bytes = fs::read(in_path).map_err(|e| format!("failed to read {in_path}: {e}"))?;
    let track = DoviTrack::parse(&bytes).map_err(|e| e.to_string())?;
    let resident = track.resident_sample_count(&bytes);
    if resident == 0 {
        return Err("MP4 contains no resident video samples".into());
    }
    if frame_index >= resident {
        return Err(format!(
            "requested frame #{frame_index} exceeds {resident} resident samples"
        ));
    }

    let full_range = track
        .dovi_config
        .map(|c| c.dv_profile == 5)
        .unwrap_or(false);

    let mut decoder = open_native_hevc_decoder(HevcDecoderConfig {
        width: u32::from(track.width),
        height: u32::from(track.height),
        hvcc: track.hvcc_bytes.clone(),
        nal_length_size: track.nal_length_size as u8,
        full_range,
    })
    .map_err(|e| e.to_string())?;

    let mut rpu_by_pts: HashMap<i64, Vec<u8>> = HashMap::new();
    let mut rpu_in_order: Vec<Vec<u8>> = Vec::new();
    let mut decoded_count = 0usize;
    let mut target_frame = None;

    let t_decode = Instant::now();
    for sample in track.samples.iter().take(resident) {
        let pts_i64 = sample.pts as i64;
        if let Some(raw_rpu) = track.extract_sample_rpus(&bytes, sample).first() {
            rpu_by_pts.insert(pts_i64, raw_rpu.to_vec());
            rpu_in_order.push(raw_rpu.to_vec());
        }
        if let Some(sample_bytes) = track.sample_bytes(&bytes, sample) {
            let frames = decoder
                .push_access_unit(sample_bytes, pts_i64)
                .map_err(|e| e.to_string())?;
            for f in frames {
                if decoded_count == frame_index {
                    target_frame = Some(f);
                } else {
                    decoder.recycle_frame(f);
                }
                decoded_count += 1;
            }
            if target_frame.is_some() {
                break;
            }
        }
    }
    if target_frame.is_none() {
        let flushed = decoder.flush().map_err(|e| e.to_string())?;
        for f in flushed {
            if decoded_count == frame_index {
                target_frame = Some(f);
            } else {
                decoder.recycle_frame(f);
            }
            decoded_count += 1;
        }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

    let frame = target_frame.ok_or_else(|| {
        format!("decoder yielded only {decoded_count} frame(s); cannot render frame #{frame_index}")
    })?;

    let mut pipeline = DoviPipeline::new();
    let uniforms = if mode_str == "raw" {
        DoviGpuUniforms::raw_ycbcr_bypass(target)
    } else {
        let raw_rpu = rpu_by_pts
            .get(&frame.pts)
            .or_else(|| rpu_in_order.get(frame_index))
            .or_else(|| rpu_in_order.last())
            .ok_or("no Dolby Vision RPU found for target frame")?;
        let rpu = pipeline.push_rpu_nalu(raw_rpu).map_err(|e| e.to_string())?;
        println!(
            "Matched RPU:      profile={} crc=0x{:08x} (verified={}) pts={}",
            rpu.dovi_profile, rpu.crc32, rpu.crc32_verified, frame.pts
        );
        pipeline
            .build_gpu_uniforms(target)
            .ok_or("failed to build Dolby Vision GPU uniforms")?
    };

    let t_gpu = Instant::now();
    let mut renderer = DoviGpuRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm)
        .map_err(|e| e.to_string())?;
    let view = P010FrameView {
        width: frame.width,
        height: frame.height,
        y_plane: &frame.y_plane,
        y_stride_px: frame.y_stride_px,
        uv_plane: &frame.uv_plane,
        uv_stride_px: frame.uv_stride_px,
    };
    let rgba = renderer
        .render_to_rgba8(&view, &uniforms)
        .map_err(|e| e.to_string())?;
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

    let png_bytes = png::encode_rgba8_png(frame.width, frame.height, &rgba)?;
    fs::write(out_path, &png_bytes).map_err(|e| format!("failed to write {out_path}: {e}"))?;

    let gpu_info = renderer.adapter_info();
    println!(
        "HW HEVC Decoder:  {} (hw={})",
        decoder.backend_name(),
        decoder.is_hardware_accelerated()
    );
    println!(
        "GPU Renderer:     {} ({}, native_p010={})",
        gpu_info.name, gpu_info.backend, gpu_info.native_p010_unorm
    );
    println!(
        "Decoded Frame:    #{} ({}x{}, {}-bit P010, decode {:.1} ms, GPU render+readback {:.1} ms)",
        frame_index, frame.width, frame.height, frame.bit_depth, decode_ms, gpu_ms
    );
    println!(
        "Saved PNG:        {out_path} ({} bytes, mode={mode_str})",
        png_bytes.len()
    );
    Ok(())
}

fn cmd_bench_gpu(input: Option<&str>, gpu_iters: usize) -> Result<(), String> {
    let path = input.ok_or("missing <input.mp4>")?;
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let track = DoviTrack::parse(&bytes).map_err(|e| e.to_string())?;
    let resident = track.resident_sample_count(&bytes);
    if resident == 0 {
        return Err("MP4 contains no resident video samples".into());
    }

    let full_range = track
        .dovi_config
        .map(|c| c.dv_profile == 5)
        .unwrap_or(false);
    let mut decoder = open_native_hevc_decoder(HevcDecoderConfig {
        width: u32::from(track.width),
        height: u32::from(track.height),
        hvcc: track.hvcc_bytes.clone(),
        nal_length_size: track.nal_length_size as u8,
        full_range,
    })
    .map_err(|e| e.to_string())?;

    let mut pipeline = DoviPipeline::new();
    let mut last_uniforms = None;
    let target = OutputTarget::SdrBt709 { peak_nits: 203.0 };

    // 1. Measure real OS hardware HEVC 10-bit P010 decode across all resident samples
    //    recycling frames back into the decoder buffer pool (steady-state player behavior)
    let t_dec = Instant::now();
    let mut decoded_count = 0usize;
    let mut last_frame = None;
    for sample in track.samples.iter().take(resident) {
        if let Some(raw_rpu) = track.extract_sample_rpus(&bytes, sample).first() {
            let _ = pipeline
                .ingest_rpu_nalu_fast(raw_rpu)
                .map_err(|e| e.to_string())?;
            last_uniforms = pipeline.gpu_uniforms_ref(target).cloned();
        }
        if let Some(sample_bytes) = track.sample_bytes(&bytes, sample) {
            let frames = decoder
                .push_access_unit(sample_bytes, sample.pts as i64)
                .map_err(|e| e.to_string())?;
            for f in frames {
                if let Some(prev) = last_frame.replace(f) {
                    decoder.recycle_frame(prev);
                }
                decoded_count += 1;
            }
        }
    }
    let flushed = decoder.flush().map_err(|e| e.to_string())?;
    for f in flushed {
        if let Some(prev) = last_frame.replace(f) {
            decoder.recycle_frame(prev);
        }
        decoded_count += 1;
    }
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let dec_fps = decoded_count as f64 / dec_secs.max(1e-9);
    let dec_ms = (dec_secs * 1000.0) / decoded_count.max(1) as f64;

    let sample_frame = last_frame.ok_or("hardware decoder produced 0 frames")?;
    let uniforms = last_uniforms.ok_or("no Dolby Vision RPU parsed")?;

    // 2. Measure real wgpu GPU upload + WGSL render throughput (zero-copy bytemuck P010 upload)
    let mut renderer = DoviGpuRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm)
        .map_err(|e| e.to_string())?;
    let view = P010FrameView {
        width: sample_frame.width,
        height: sample_frame.height,
        y_plane: &sample_frame.y_plane,
        y_stride_px: sample_frame.y_stride_px,
        uv_plane: &sample_frame.uv_plane,
        uv_stride_px: sample_frame.uv_stride_px,
    };

    // Warmup 5 frames
    for _ in 0..5 {
        renderer
            .render_offscreen(&view, &uniforms)
            .map_err(|e| e.to_string())?;
    }
    renderer.wait_idle();

    let t_gpu = Instant::now();
    for _ in 0..gpu_iters {
        renderer
            .render_offscreen(&view, &uniforms)
            .map_err(|e| e.to_string())?;
    }
    renderer.wait_idle();
    let gpu_secs = t_gpu.elapsed().as_secs_f64();
    let gpu_fps = gpu_iters as f64 / gpu_secs.max(1e-9);
    let gpu_ms = (gpu_secs * 1000.0) / gpu_iters.max(1) as f64;

    // 3. Measure pure resident GPU shader throughput (zero PCIe copy — external DXGI/IOSurface/DMA-BUF bound)
    let shader_iters = (gpu_iters * 3).max(500);
    let t_sh = Instant::now();
    for _ in 0..shader_iters {
        renderer
            .render_resident_offscreen(&uniforms)
            .map_err(|e| e.to_string())?;
    }
    renderer.wait_idle();
    let sh_secs = t_sh.elapsed().as_secs_f64();
    let sh_fps = shader_iters as f64 / sh_secs.max(1e-9);
    let sh_ms = (sh_secs * 1000.0) / shader_iters as f64;

    // 4. Measure steady-state GPU render + zero-copy mapped RGBA8 readback
    let rb_iters = gpu_iters.clamp(5, 30);
    let mut checksum = 0u64;
    let t_rb = Instant::now();
    for _ in 0..rb_iters {
        renderer
            .render_to_rgba8_with(&view, &uniforms, |mapped, _pitch| {
                checksum = checksum.wrapping_add(u64::from(mapped[0]));
            })
            .map_err(|e| e.to_string())?;
    }
    let rb_secs = t_rb.elapsed().as_secs_f64();
    let rb_fps = rb_iters as f64 / rb_secs.max(1e-9);
    let rb_ms = (rb_secs * 1000.0) / rb_iters as f64;
    let _ = checksum;

    let gpu_info = renderer.adapter_info();
    println!(
        "HW HEVC Decode:   {} -> {} frames ({}x{} 10-bit P010, pooled) in {:.1} ms -> {:.2} ms/frame ({:.1} fps)",
        decoder.backend_name(),
        decoded_count,
        sample_frame.width,
        sample_frame.height,
        dec_secs * 1000.0,
        dec_ms,
        dec_fps
    );
    println!(
        "GPU Upload+Draw:  {} ({}, native_p010={}) -> {} frames in {:.1} ms -> {:.3} ms/frame ({:.1} fps)",
        gpu_info.name,
        gpu_info.backend,
        gpu_info.native_p010_unorm,
        gpu_iters,
        gpu_secs * 1000.0,
        gpu_ms,
        gpu_fps
    );
    println!(
        "GPU Zero-Copy:    {} resident frames (shader-only, no PCIe) in {:.1} ms -> {:.3} ms/frame ({:.1} fps)",
        shader_iters,
        sh_secs * 1000.0,
        sh_ms,
        sh_fps
    );
    println!(
        "GPU + Readback:   {} frames ({}x{} RGBA8, mapped) in {:.1} ms -> {:.2} ms/frame ({:.1} fps)",
        rb_iters,
        sample_frame.width,
        sample_frame.height,
        rb_secs * 1000.0,
        rb_ms,
        rb_fps
    );
    Ok(())
}
