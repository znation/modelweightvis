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
        codes.extend(v.iter().map(|&x| code(x, m)));
    }
    (scales, codes)
}

/// `x`'s code in a tensor whose largest magnitude is `m > 0`.
fn code(x: f32, m: f32) -> i8 {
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
}

/// Set on a [`SparseFrame::tensors`] entry sent as a list of nonzero bins.
pub const SPARSE_BIT: u32 = 1 << 31;

/// A frame with only its nonzero tensors: a mixture-of-experts model lights
/// 8 of each layer's experts per token, and an embedding table a few rows.
///
/// `tensors` lists the tensors with any nonzero code, ascending, each with
/// its scale in `scales`. A tensor whose nonzero bins are few is flagged with
/// [`SPARSE_BIT`]: its entry in `index` is a count `k` followed by `k` bin
/// offsets within the tensor, with their codes in `sparse`. Every other
/// listed tensor has all its codes, in order, in `dense`. Absent tensors are
/// zero. `overlay.js` decodes the same layout.
#[derive(Debug, Default, PartialEq)]
pub struct SparseFrame {
    pub tensors: Vec<u32>,
    pub scales: Vec<f32>,
    pub dense: Vec<i8>,
    pub index: Vec<u32>,
    pub sparse: Vec<i8>,
}

/// Encode `flat` (the concatenation of tensors of `sizes`) as a
/// [`SparseFrame`], with the codes of [`encode_bins`].
pub fn encode_sparse(flat: &[f32], sizes: &[usize]) -> SparseFrame {
    let mut f = SparseFrame::default();
    let mut off = 0;
    for (ti, &n) in sizes.iter().enumerate() {
        let v = &flat[off..off + n];
        off += n;
        let m = v.iter().fold(0f32, |a, x| a.max(x.abs()));
        if m == 0.0 || !m.is_finite() {
            continue;
        }
        let nonzero = v.iter().filter(|&&x| code(x, m) != 0).count();
        if nonzero == 0 {
            continue;
        }
        f.scales.push(m);
        // An offset and a code cost 5 bytes, a code in full 1.
        if nonzero * 5 < n {
            f.tensors.push(ti as u32 | SPARSE_BIT);
            f.index.push(nonzero as u32);
            for (i, &x) in v.iter().enumerate() {
                let c = code(x, m);
                if c != 0 {
                    f.index.push(i as u32);
                    f.sparse.push(c);
                }
            }
        } else {
            f.tensors.push(ti as u32);
            f.dense.extend(v.iter().map(|&x| code(x, m)));
        }
    }
    f
}

/// Little-endian bytes of `v`.
pub fn le_bytes<T: Copy, const N: usize>(v: &[T], to: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| to(x)).collect()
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

    /// Inverse of [`encode_sparse`], into per-tensor scales and codes.
    fn decode_sparse(f: &SparseFrame, sizes: &[usize]) -> (Vec<f32>, Vec<i8>) {
        let offs: Vec<usize> = sizes.iter().scan(0, |o, &n| { *o += n; Some(*o - n) }).collect();
        let mut scales = vec![0f32; sizes.len()];
        let mut codes = vec![0i8; sizes.iter().sum()];
        let (mut d, mut ix, mut sp) = (0, 0, 0);
        for (&t, &m) in f.tensors.iter().zip(&f.scales) {
            let ti = (t & !SPARSE_BIT) as usize;
            scales[ti] = m;
            if t & SPARSE_BIT != 0 {
                let k = f.index[ix] as usize;
                for &i in &f.index[ix + 1..ix + 1 + k] {
                    codes[offs[ti] + i as usize] = f.sparse[sp];
                    sp += 1;
                }
                ix += 1 + k;
            } else {
                codes[offs[ti]..offs[ti] + sizes[ti]].copy_from_slice(&f.dense[d..d + sizes[ti]]);
                d += sizes[ti];
            }
        }
        (scales, codes)
    }

    #[test]
    fn sparse_frames_carry_the_same_codes_and_drop_zero_tensors() {
        let sizes = [6, 0, 4, 20, 3];
        let mut flat = vec![0f32; 33];
        flat[..6].copy_from_slice(&[1.0, -2.0, 0.5, 0.0, 3.0, 4.0]);
        // tensor 2 stays zero; tensor 3 has two nonzero bins of 20: sparse.
        flat[10 + 4] = -7.0;
        flat[10 + 17] = 0.25;
        flat[30..33].copy_from_slice(&[f32::NAN, 1.0, 1.0]);
        let f = encode_sparse(&flat, &sizes);
        assert_eq!(f.tensors, vec![0, 3 | SPARSE_BIT, 4]);
        assert_eq!(f.index, vec![2, 4, 17]);
        let (scales, codes) = decode_sparse(&f, &sizes);
        let (want_scales, want_codes) = encode_bins(&flat, &sizes);
        assert_eq!(codes, want_codes);
        for (a, b) in scales.iter().zip(&want_scales) {
            assert!(a == b || *a == 0.0, "{scales:?} vs {want_scales:?}");
        }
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
