//! Production CLI for inspecting, extracting, benchmarking, and generating GPU
//! WGSL shaders for Dolby Vision MP4/HEVC streams.

#![forbid(unsafe_code)]

use baka_dovi_container::DoviTrack;
use baka_dovi_core::{DOVI_RENDER_WGSL, DoviPipeline, MappingCurve, OutputTarget, pq12_to_nits};
use std::{env, fs, path::Path, process, time::Instant};

fn usage() {
    eprintln!(
        "baka-dovi {}\n\n\
         USAGE:\n\
         \x20 baka-dovi inspect <input.mp4>               Inspect container, dvcC, and first RPU\n\
         \x20 baka-dovi rpu <input.mp4> [limit]           Parse & CRC-verify RPU frames\n\
         \x20 baka-dovi extract-rpu <input.mp4> <out.bin> Extract Annex-B NAL_UNSPEC62 RPU stream\n\
         \x20 baka-dovi eval <input.mp4> [sdr|hdr10]      Evaluate reshaping + BT.2390 color on sample pixels\n\
         \x20 baka-dovi shader-dump [output.wgsl]         Emit production wgpu WGSL Dolby Vision shader\n\
         \x20 baka-dovi bench <input.mp4> [iterations]    Benchmark RPU parsing + GPU uniform packing",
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
        "shader-dump" => cmd_shader_dump(args.get(2).map(String::as_str)),
        "bench" => cmd_bench(
            args.get(2).map(String::as_str),
            args.get(3)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(50),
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
                        .curves
                        .iter()
                        .map(|cv| match cv {
                            MappingCurve::Poly { order, .. } => format!("Poly(ord={order})"),
                            MappingCurve::Mmr { order, .. } => format!("MMR(ord={order})"),
                        })
                        .collect();
                    println!(
                        "  Channel {c} Map:  {} pieces [{}]",
                        comp.curves.len(),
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
            let _u = pipeline.build_gpu_uniforms(target);
            total_frames += 1;
        }
    }
    let elapsed = start.elapsed();
    let fps = total_frames as f64 / elapsed.as_secs_f64();
    let us_per_frame = (elapsed.as_secs_f64() * 1_000_000.0) / total_frames as f64;
    println!(
        "Benchmarked {total_frames} RPU+LUT+Uniform frames ({} unique x {iterations} iters) in {:.2} ms -> {:.1} us/frame ({:.0} frames/sec)",
        rpu_packets.len(),
        elapsed.as_secs_f64() * 1000.0,
        us_per_frame,
        fps
    );
    Ok(())
}
