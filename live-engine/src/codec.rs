//! Frame encoding: one signed byte per display bin, log-coded per tensor.
//!
//! Per tensor, `scale = max |v|` and each value becomes `sign · code` with
//! `code = 127 + round(8 · log2(|v| / scale))`, clipped to `1..=127`; values
//! more than ~16 octaves below the max become 0. Relative error is at most
//! `2^(1/16)`. Log coding keeps small bins meaningful, which matters because
//! the viewer shows each bin relative to its own baseline, not to the
//! tensor's maximum. `overlay.js` decodes with the same constants.

pub const CODES_PER_OCTAVE: f64 = 8.0;

/// Encode `flat` (the concatenation of tensors of `sizes`) into per-tensor
/// scales and one `i8` code per bin.
pub fn encode_bins(flat: &[f32], sizes: &[usize]) -> (Vec<f32>, Vec<i8>) {
    let mut scales = Vec::with_capacity(sizes.len());
    let mut codes = Vec::with_capacity(flat.len());
    let mut off = 0;
    for &n in sizes {
        let v = &flat[off..off + n];
        off += n;
        let m = v.iter().fold(0f32, |a, x| a.max(x.abs()));
        let m = if m.is_finite() { m } else { 0.0 };
        scales.push(m);
        if m == 0.0 {
            codes.extend(std::iter::repeat_n(0i8, n));
            continue;
        }
        codes.extend(v.iter().map(|&x| {
            let a = x.abs();
            if a == 0.0 || !a.is_finite() {
                return 0;
            }
            let code = (CODES_PER_OCTAVE * (a as f64 / m as f64).log2()).round() + 127.0;
            let code = code.clamp(0.0, 127.0) as i8;
            if x < 0.0 {
                -code
            } else {
                code
            }
        }));
    }
    (scales, codes)
}

/// Inverse of [`encode_bins`] (mirrors the decoder in `overlay.js`).
#[cfg(test)]
pub fn decode_bins(scales: &[f32], codes: &[i8], sizes: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(codes.len());
    let mut off = 0;
    for (&n, &m) in sizes.iter().zip(scales) {
        out.extend(codes[off..off + n].iter().map(|&c| {
            if c == 0 {
                return 0.0;
            }
            let v = m * 2f32.powf((c.unsigned_abs() as f32 - 127.0) / CODES_PER_OCTAVE as f32);
            if c < 0 {
                -v
            } else {
                v
            }
        }));
        off += n;
    }
    out
}

/// Standard base64 (RFC 4648, padded); frames are sent as JSON text.
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_relative_error_is_within_half_a_code() {
        let flat: Vec<f32> = (0..200)
            .map(|i| (i as f32 * 0.37).sin() * 10f32.powi(i % 5 - 2))
            .collect();
        let sizes = [120, 80];
        let (scales, codes) = encode_bins(&flat, &sizes);
        let back = decode_bins(&scales, &codes, &sizes);
        let tol = 2f32.powf(1.0 / 16.0) * 1.0001;
        for (i, (&a, &b)) in flat.iter().zip(&back).enumerate() {
            let m = if i < 120 { scales[0] } else { scales[1] };
            if a.abs() < m * 2f32.powf(-15.0) {
                continue; // below the code range: may round to zero
            }
            assert_eq!(a.signum(), b.signum(), "sign at {i}");
            let r = (a / b).abs();
            assert!(r <= tol && r >= 1.0 / tol, "bin {i}: {a} vs {b}");
        }
    }

    #[test]
    fn zero_empty_and_non_finite_tensors_encode_as_zero() {
        let (scales, codes) = encode_bins(&[0.0, 0.0, f32::NAN, 1.0], &[2, 0, 2]);
        assert_eq!(scales, vec![0.0, 0.0, 1.0]);
        assert_eq!(codes, vec![0, 0, 0, 127]);
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        for (input, want) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(input.as_bytes()), want);
        }
    }
}
