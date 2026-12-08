//! HEVC NAL unit scanners (HVCC length-prefixed MP4 samples and Annex-B byte streams)
//! for extracting Dolby Vision `NAL_UNSPEC62` RPU units.

/// HEVC NAL unit type for Dolby Vision RPU (`UNSPEC62`, first byte `0x7c`).
pub const HEVC_NAL_UNSPEC62: u8 = 62;
/// HEVC NAL unit type for Dolby Vision Enhancement Layer (`UNSPEC63`, first byte `0x7e`).
pub const HEVC_NAL_UNSPEC63: u8 = 63;

/// Extract all `NAL_UNSPEC62` Dolby Vision RPU payloads from a length-prefixed
/// MP4/HVCC video sample (`nal_length_size` is typically 4 from `hvcC`).
///
/// Returned slices start after the 2-byte HEVC NAL header (`0x7c 0x01`), i.e.
/// beginning with the Dolby Vision `0x19` RPU prefix byte.
pub fn extract_rpu_nalus_from_hvcc_sample(sample: &[u8], nal_length_size: usize) -> Vec<&[u8]> {
    let mut out = Vec::new();
    if !(1..=4).contains(&nal_length_size) {
        return out;
    }
    let mut pos = 0usize;
    while pos + nal_length_size <= sample.len() {
        let mut nal_len = 0usize;
        for i in 0..nal_length_size {
            nal_len = (nal_len << 8) | (sample[pos + i] as usize);
        }
        pos += nal_length_size;
        let Some(end) = pos.checked_add(nal_len) else {
            break;
        };
        if end > sample.len() {
            break;
        }
        let nal = &sample[pos..end];
        if nal.len() >= 3 {
            let nal_type = (nal[0] >> 1) & 0x3f;
            if nal_type == HEVC_NAL_UNSPEC62 {
                out.push(&nal[2..]);
            }
        }
        pos = end;
    }
    out
}

/// Extract all `NAL_UNSPEC62` Dolby Vision RPU payloads from an Annex-B HEVC byte stream
/// (`00 00 01` or `00 00 00 01` start codes).
pub fn extract_rpu_nalus_from_annexb(stream: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 <= stream.len() {
        if stream[i] == 0 && stream[i + 1] == 0 {
            if stream[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            } else if i + 4 <= stream.len() && stream[i + 2] == 0 && stream[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }

    let mut out = Vec::new();
    for idx in 0..starts.len() {
        let payload_start = starts[idx].1;
        let payload_end = if idx + 1 < starts.len() {
            starts[idx + 1].0
        } else {
            stream.len()
        };
        if payload_end > payload_start + 2 {
            let nal = &stream[payload_start..payload_end];
            let nal_type = (nal[0] >> 1) & 0x3f;
            if nal_type == HEVC_NAL_UNSPEC62 {
                out.push(&nal[2..]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_unspec62_from_hvcc_and_annexb() {
        let rpu_body = [0x19u8, 0x08, 0x09, 0xaa, 0xbb];
        // HVCC with 4-byte length prefix
        let mut hvcc = Vec::new();
        hvcc.extend_from_slice(&4u32.to_be_bytes());
        hvcc.extend_from_slice(&[0x26, 0x01, 0x00, 0x00]); // IDR slice
        hvcc.extend_from_slice(&((2 + rpu_body.len()) as u32).to_be_bytes());
        hvcc.extend_from_slice(&[0x7c, 0x01]);
        hvcc.extend_from_slice(&rpu_body);

        let found = extract_rpu_nalus_from_hvcc_sample(&hvcc, 4);
        assert_eq!(found, vec![&rpu_body[..]]);

        // Annex-B
        let mut annexb = vec![0, 0, 0, 1, 0x26, 0x01, 0x00, 0, 0, 0, 1, 0x7c, 0x01];
        annexb.extend_from_slice(&rpu_body);
        assert_eq!(extract_rpu_nalus_from_annexb(&annexb), vec![&rpu_body[..]]);
    }
}
