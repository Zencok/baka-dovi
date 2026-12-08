//! Slicing-by-4 MPEG-2 CRC-32 (`0x04C11DB7`, init `0xFFFFFFFF`, MSB-first, no final XOR)
//! used by Dolby Vision RPU payloads.

const POLY: u32 = 0x04C1_1DB7;

const fn build_tables() -> [[u32; 256]; 4] {
    let mut tables = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ POLY;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 4 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev << 8) ^ tables[0][(prev >> 24) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
}

static CRC_TABLES: [[u32; 256]; 4] = build_tables();

/// Compute MPEG-2 CRC-32 over `data` using Slicing-by-4 parallel table lookups.
#[inline]
pub fn crc32_mpeg2(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let (chunks, rem) = data.as_chunks::<4>();
    let t0 = &CRC_TABLES[0];
    let t1 = &CRC_TABLES[1];
    let t2 = &CRC_TABLES[2];
    let t3 = &CRC_TABLES[3];

    for chunk in chunks {
        let w = crc ^ u32::from_be_bytes(*chunk);
        crc = t3[(w >> 24) as usize]
            ^ t2[((w >> 16) & 0xff) as usize]
            ^ t1[((w >> 8) & 0xff) as usize]
            ^ t0[(w & 0xff) as usize];
    }

    for &b in rem {
        let idx = (((crc >> 24) as u8) ^ b) as usize;
        crc = (crc << 8) ^ t0[idx];
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_standard_mpeg2_check_value() {
        // Standard CRC-32/MPEG-2 check value for "123456789" is 0x0376E6E7.
        assert_eq!(crc32_mpeg2(b"123456789"), 0x0376_E6E7);
        // Verify unaligned lengths (0..=16) match byte-by-byte reference
        let sample = b"DolbyVisionProfile5IPTPQc2TestVector!";
        for len in 0..=sample.len() {
            let slice = &sample[..len];
            let mut ref_crc = 0xFFFF_FFFFu32;
            for &b in slice {
                let idx = (((ref_crc >> 24) as u8) ^ b) as usize;
                ref_crc = (ref_crc << 8) ^ CRC_TABLES[0][idx];
            }
            assert_eq!(crc32_mpeg2(slice), ref_crc, "len={len}");
        }
    }
}
