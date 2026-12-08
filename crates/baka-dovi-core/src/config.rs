//! ISO/IEC 14496-15 Dolby Vision Decoder Configuration Record (`dvcC` / `dvvC` / `dvwC`).

use crate::{DoviError, Result};

/// Parsed Dolby Vision decoder configuration record (`dvcC` / `dvvC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoviConfigRecord {
    pub dv_version_major: u8,
    pub dv_version_minor: u8,
    pub dv_profile: u8,
    pub dv_level: u8,
    pub rpu_present_flag: bool,
    pub el_present_flag: bool,
    pub bl_present_flag: bool,
    pub dv_bl_signal_compatibility_id: u8,
    pub dv_md_compression: u8,
}

impl DoviConfigRecord {
    /// Parse a 24-byte (or at least 5-byte) `dvcC` / `dvvC` box payload.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 5 {
            return Err(DoviError::InvalidSyntax(
                "dvcC/dvvC configuration record requires at least 5 bytes".into(),
            ));
        }
        let dv_version_major = bytes[0];
        let dv_version_minor = bytes[1];
        let b2 = bytes[2];
        let b3 = bytes[3];
        let b4 = bytes[4];

        let dv_profile = (b2 >> 1) & 0x7f;
        let dv_level = ((b2 & 0x01) << 5) | ((b3 >> 3) & 0x1f);
        let rpu_present_flag = ((b3 >> 2) & 0x01) != 0;
        let el_present_flag = ((b3 >> 1) & 0x01) != 0;
        let bl_present_flag = (b3 & 0x01) != 0;
        let dv_bl_signal_compatibility_id = (b4 >> 4) & 0x0f;
        let dv_md_compression = (b4 >> 2) & 0x03;

        Ok(Self {
            dv_version_major,
            dv_version_minor,
            dv_profile,
            dv_level,
            rpu_present_flag,
            el_present_flag,
            bl_present_flag,
            dv_bl_signal_compatibility_id,
            dv_md_compression,
        })
    }

    /// Standard MIME / RFC 6381 codec string (e.g. `dvhe.05.04`, `dvh1.08.06`).
    pub fn codec_string(&self, sample_entry: &str) -> String {
        let prefix = match sample_entry {
            "dvh1" | "dvhe" | "dav1" | "dva1" | "dvav" => sample_entry,
            _ if self.dv_profile == 10 => "dav1",
            _ => "dvhe",
        };
        format!("{prefix}.{:02}.{:02}", self.dv_profile, self.dv_level)
    }

    /// Human-readable profile summary.
    pub fn profile_description(&self) -> &'static str {
        match (self.dv_profile, self.dv_bl_signal_compatibility_id) {
            (5, _) => "Profile 5 (HEVC 10-bit IPTPQc2, single-layer reshaping)",
            (7, 6) => "Profile 7 (HEVC 10-bit BL + EL, Blu-ray HDR10 compatible)",
            (7, _) => "Profile 7 (HEVC 10-bit dual-layer)",
            (8, 1) => "Profile 8.1 (HEVC 10-bit HDR10 PQ cross-compatible)",
            (8, 2) => "Profile 8.2 (HEVC 10-bit SDR cross-compatible)",
            (8, 4) => "Profile 8.4 (HEVC 10-bit HLG cross-compatible)",
            (8, _) => "Profile 8 (HEVC 10-bit single-layer)",
            (10, 0) => "Profile 10.0 (AV1 10-bit IPTPQc2)",
            (10, 1) => "Profile 10.1 (AV1 10-bit HDR10 PQ compatible)",
            (10, 4) => "Profile 10.4 (AV1 10-bit HLG compatible)",
            _ => "Dolby Vision",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qq_music_profile5_dvcc() {
        // Real QQ Music MV dvcC payload: 01 00 0a 25 00 ...
        let raw = [0x01, 0x00, 0x0a, 0x25, 0x00, 0x00, 0x00, 0x00];
        let cfg = DoviConfigRecord::parse(&raw).unwrap();
        assert_eq!(cfg.dv_version_major, 1);
        assert_eq!(cfg.dv_version_minor, 0);
        assert_eq!(cfg.dv_profile, 5);
        assert_eq!(cfg.dv_level, 4);
        assert!(cfg.rpu_present_flag);
        assert!(!cfg.el_present_flag);
        assert!(cfg.bl_present_flag);
        assert_eq!(cfg.dv_bl_signal_compatibility_id, 0);
        assert_eq!(cfg.codec_string("dvh1"), "dvh1.05.04");
    }
}
