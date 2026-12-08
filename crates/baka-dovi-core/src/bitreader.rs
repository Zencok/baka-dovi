//! Bounds-checked MSB bitstream reader and ITU-T H.265 RBSP de-emulation.
//!
//! Uses 64-bit big-endian peeks and hardware `leading_zeros` (`LZCNT`/`CLZ`) for
//! high-throughput fixed-width reads and Exp-Golomb (`ue`/`se`) decoding.

use crate::{DoviError, Result};

/// Strip H.265 emulation prevention bytes (`0x00 0x00 0x03` -> `0x00 0x00`) into `out`,
/// reusing `out`'s existing capacity to avoid per-frame heap allocations.
pub fn unescape_rbsp_into(src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(src.len());

    // Fast path: scan for `0x03` preceded by two zero bytes and bulk-copy spans between them.
    let mut i = 0usize;
    let mut copy_start = 0usize;
    let len = src.len();
    while i + 2 < len {
        if src[i] == 0x00 && src[i + 1] == 0x00 && src[i + 2] == 0x03 {
            out.extend_from_slice(&src[copy_start..i + 2]);
            i += 3;
            copy_start = i;
        } else {
            i += 1;
        }
    }
    out.extend_from_slice(&src[copy_start..]);
}

/// Strip H.265 emulation prevention bytes (`0x00 0x00 0x03` -> `0x00 0x00`).
pub fn unescape_rbsp(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    unescape_rbsp_into(src, &mut out);
    out
}

/// MSB-first bit reader over an immutable byte slice.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_len: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            bit_len: data.len().saturating_mul(8),
        }
    }

    #[inline]
    pub fn bits_read(&self) -> usize {
        self.bit_pos
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        self.bit_len.saturating_sub(self.bit_pos)
    }

    #[inline]
    pub fn is_byte_aligned(&self) -> bool {
        (self.bit_pos & 7) == 0
    }

    #[inline]
    pub fn align_to_byte(&mut self) -> Result<()> {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.skip(8 - rem)?;
        }
        Ok(())
    }

    #[inline]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        let next = self
            .bit_pos
            .checked_add(n)
            .ok_or(DoviError::UnexpectedEof)?;
        if next > self.bit_len {
            return Err(DoviError::UnexpectedEof);
        }
        self.bit_pos = next;
        Ok(())
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<bool> {
        if self.bit_pos >= self.bit_len {
            return Err(DoviError::UnexpectedEof);
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((byte >> shift) & 1) != 0)
    }

    /// Peek up to 57 bits left-aligned in a `u64` when 8 bytes are available from `bit_pos >> 3`.
    #[inline]
    fn peek_aligned_u64(&self) -> Option<u64> {
        let byte_idx = self.bit_pos >> 3;
        let tail = self.data.get(byte_idx..byte_idx + 8)?;
        let word = u64::from_be_bytes([
            tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
        ]);
        Some(word << (self.bit_pos & 7))
    }

    #[inline]
    pub fn read_u64(&mut self, n: usize) -> Result<u64> {
        if n == 0 {
            return Ok(0);
        }
        if n > 64 {
            return Err(DoviError::InvalidSyntax("bit read exceeds 64 bits".into()));
        }
        if self.bits_remaining() < n {
            return Err(DoviError::UnexpectedEof);
        }
        // Fast path: single 64-bit load + shift for all common reads (n <= 57).
        if n <= 57
            && let Some(aligned) = self.peek_aligned_u64()
        {
            self.bit_pos += n;
            return Ok(aligned >> (64 - n));
        }

        let mut val = 0u64;
        let mut left = n;
        while left > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let avail = 8 - bit_off;
            let take = avail.min(left);
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (self.data[byte_idx] >> (avail - take)) & mask;
            val = (val << take) | (chunk as u64);
            self.bit_pos += take;
            left -= take;
        }
        Ok(val)
    }

    #[inline]
    pub fn read_u32(&mut self, n: usize) -> Result<u32> {
        Ok(self.read_u64(n)? as u32)
    }

    #[inline]
    pub fn read_u16(&mut self, n: usize) -> Result<u16> {
        Ok(self.read_u64(n)? as u16)
    }

    #[inline]
    pub fn read_u8(&mut self, n: usize) -> Result<u8> {
        Ok(self.read_u64(n)? as u8)
    }

    /// Read two's-complement signed integer of `n` bits (`1..=64`).
    #[inline]
    pub fn read_i64(&mut self, n: usize) -> Result<i64> {
        if n == 0 {
            return Ok(0);
        }
        let raw = self.read_u64(n)?;
        if n == 64 {
            return Ok(raw as i64);
        }
        let shift = 64 - n;
        Ok(((raw << shift) as i64) >> shift)
    }

    /// Read unsigned Exp-Golomb code `ue(v)` using hardware `leading_zeros` when available.
    #[inline]
    pub fn read_ue(&mut self) -> Result<u64> {
        if let Some(aligned) = self.peek_aligned_u64() {
            let lz = aligned.leading_zeros() as usize;
            if lz == 0 {
                self.bit_pos += 1;
                return Ok(0);
            }
            if lz <= 27 && (2 * lz + 1) <= 57 {
                // `aligned` holds `lz` zeros, then `1`, then `lz` suffix bits in its top `2*lz+1` bits.
                let code_num = (aligned >> (64 - (2 * lz + 1))) - 1;
                self.bit_pos += 2 * lz + 1;
                return Ok(code_num);
            }
        }

        let mut leading_zeros = 0usize;
        while !self.read_bit()? {
            leading_zeros += 1;
            if leading_zeros > 32 {
                return Err(DoviError::InvalidSyntax(
                    "exp-golomb ue(v) exceeds 32 leading zeros".into(),
                ));
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_u64(leading_zeros)?;
        Ok(((1u64 << leading_zeros) - 1).saturating_add(suffix))
    }

    /// Read signed Exp-Golomb code `se(v)`.
    #[inline]
    pub fn read_se(&mut self) -> Result<i64> {
        let code = self.read_ue()?;
        let mag = code.div_ceil(2) as i64;
        if (code & 1) == 1 { Ok(mag) } else { Ok(-mag) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unescapes_emulation_prevention_three_byte() {
        let src = [0x00, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x00, 0x02];
        assert_eq!(
            unescape_rbsp(&src),
            vec![0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02]
        );
    }

    #[test]
    fn reads_exp_golomb_and_signed_bits() {
        // ue: 1 -> 0, 010 -> 1, 011 -> 2, 00100 -> 3 => bits: 1 010 011 0 0100 0000
        let buf = [0b1010_0110, 0b0100_0000, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut r = BitReader::new(&buf);
        assert_eq!(r.read_ue().unwrap(), 0);
        assert_eq!(r.read_ue().unwrap(), 1);
        assert_eq!(r.read_ue().unwrap(), 2);
        assert_eq!(r.read_ue().unwrap(), 3);
    }
}
