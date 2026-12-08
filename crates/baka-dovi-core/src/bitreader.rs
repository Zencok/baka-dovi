//! Bounds-checked MSB bitstream reader and ITU-T H.265 RBSP de-emulation.

use crate::{DoviError, Result};

/// Strip H.265 emulation prevention bytes (`0x00 0x00 0x03` -> `0x00 0x00`).
pub fn unescape_rbsp(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    let mut zeros = 0u32;
    for &b in src {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0x00 {
            zeros = zeros.saturating_add(1);
        } else {
            zeros = 0;
        }
    }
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

    pub fn align_to_byte(&mut self) -> Result<()> {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            let skip = 8 - rem;
            self.skip(skip)?;
        }
        Ok(())
    }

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
    pub fn read_i64(&mut self, n: usize) -> Result<i64> {
        if n == 0 {
            return Ok(0);
        }
        let raw = self.read_u64(n)?;
        if n == 64 {
            return Ok(raw as i64);
        }
        let sign_bit = 1u64 << (n - 1);
        if (raw & sign_bit) != 0 {
            let ext = !((1u64 << n) - 1);
            Ok((raw | ext) as i64)
        } else {
            Ok(raw as i64)
        }
    }

    /// Read unsigned Exp-Golomb code `ue(v)`.
    pub fn read_ue(&mut self) -> Result<u64> {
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
        let buf = [0b1010_0110, 0b0100_0000];
        let mut r = BitReader::new(&buf);
        assert_eq!(r.read_ue().unwrap(), 0);
        assert_eq!(r.read_ue().unwrap(), 1);
        assert_eq!(r.read_ue().unwrap(), 2);
        assert_eq!(r.read_ue().unwrap(), 3);
    }
}
