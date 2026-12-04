//! Display bins: how each weight matrix's per-weight importance
//! `W_ij · x_j · δ_i` is summed into a coarse `rb × cb` grid.
//!
//! A bin's value is the net first-order effect of zeroing that block of
//! weights. Grids are sized from the tensor's rectangle in the viewer (about
//! `px_per_bin` canvas pixels per bin), with bin counts that divide the matrix
//! so every bin covers the same number of weights. Rows of the embedding and
//! unembedding are *sparse*: one token touches only its own rows, so those
//! grids use one bin per canvas pixel of height, rounded down.

use std::collections::HashMap;

use candle_core::{DType, Result, Tensor, D};

/// Which part of the model a binned tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A linear layer; the index is into [`super::model::DenseModel::taps`].
    Dense(usize),
    /// The token embedding (one row per step).
    Embed,
    /// The unembedding (rows of the chosen token and the runner-up).
    Unembed,
}

#[derive(Debug, Clone)]
pub struct TensorBins {
    pub name: String,
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    pub rb: usize,
    pub cb: usize,
}

impl TensorBins {
    pub fn len(&self) -> usize {
        self.rb * self.cb
    }
}

/// The largest divisor of `n` that is at most `cap` (at least 1).
pub fn largest_divisor_at_most(n: usize, cap: usize) -> usize {
    (1..=cap.min(n).max(1))
        .rev()
        .find(|d| n.is_multiple_of(*d))
        .unwrap_or(1)
}

/// Bin counts `(rb, cb)` for a `rows × cols` matrix drawn in a `w × h` canvas-px
/// rectangle (`None`: assume 1024 × 1024).
pub fn choose_bins(
    rows: usize,
    cols: usize,
    bbox_wh: Option<(f64, f64)>,
    px_per_bin: usize,
    sparse_rows: bool,
) -> (usize, usize) {
    let (w, h) = bbox_wh.unwrap_or((1024.0, 1024.0));
    let px = px_per_bin.max(1) as f64;
    let target_r = ((h / px).ceil() as usize).max(1);
    let target_c = ((w / px).ceil() as usize).max(1);
    let cb = largest_divisor_at_most(cols, target_c);
    if sparse_rows {
        return ((h as usize).clamp(1, rows.max(1)), cb);
    }
    (largest_divisor_at_most(rows, target_r), cb)
}

/// Device-side binning with cached column selectors.
#[derive(Default)]
pub struct Binner {
    selectors: HashMap<(usize, usize), Tensor>,
    /// `selector ⊙ x` for this step, keyed by the input tensor's id and `cb`
    /// (q/k/v and gate/up read the same input).
    selected: HashMap<(candle_core::TensorId, usize), Tensor>,
}

impl Binner {
    /// `[in, cb]` 0/1 matrix: column `c` selects inputs `c·in/cb .. (c+1)·in/cb`.
    fn selector(&mut self, inn: usize, cb: usize, w: &Tensor) -> Result<Tensor> {
        if let Some(s) = self.selectors.get(&(inn, cb)) {
            return Ok(s.clone());
        }
        let per = inn / cb;
        let data: Vec<f32> = (0..inn)
            .flat_map(|j| (0..cb).map(move |c| if j / per == c { 1.0 } else { 0.0 }))
            .collect();
        let s = Tensor::from_vec(data, (inn, cb), w.device())?.to_dtype(w.dtype())?;
        self.selectors.insert((inn, cb), s.clone());
        Ok(s)
    }

    /// Dense block importance, flattened `[rb·cb]` (f32):
    /// `bin[r, c] = Σ_{i∈r} δ_i Σ_{j∈c} W_ij x_j`, computed as one
    /// `W @ (selector ⊙ x)` matmul so the weight is read once.
    pub fn dense(
        &mut self,
        w: &Tensor,
        x: &Tensor,
        delta: &Tensor,
        rb: usize,
        cb: usize,
    ) -> Result<Tensor> {
        let (out, inn) = w.dims2()?;
        let xs = match self.selected.get(&(x.id(), cb)) {
            Some(xs) => xs.clone(),
            None => {
                let xs = self.selector(inn, cb, w)?.broadcast_mul(&x.unsqueeze(1)?)?;
                self.selected.insert((x.id(), cb), xs.clone());
                xs
            }
        };
        let partial = w.matmul(&xs)?.to_dtype(DType::F32)?; // [out, cb]
        let delta = delta.to_dtype(DType::F32)?.unsqueeze(1)?;
        partial
            .broadcast_mul(&delta)?
            .reshape((rb, out / rb, cb))?
            .sum(1)?
            .flatten_all()
    }
}

impl Binner {
    /// Forget the previous step's selected inputs.
    pub fn new_step(&mut self) {
        self.selected.clear();
    }
}

/// Per selected row, `W[row, j] · v_j` pooled into `cb` column bins: `[k, cb]`
/// (f32). The caller scales each row by its coefficient and scatters rows into
/// row bins with [`scatter_sparse`].
pub fn pool_rows(w: &Tensor, rows: &[u32], v: &Tensor, cb: usize) -> Result<Tensor> {
    let (_, inn) = w.dims2()?;
    let idx = Tensor::from_slice(rows, rows.len(), w.device())?;
    let contrib = w.index_select(&idx, 0)?.broadcast_mul(&v.unsqueeze(0)?)?;
    contrib
        .to_dtype(DType::F32)?
        .reshape((rows.len(), cb, inn / cb))?
        .sum(D::Minus1)
}

/// Add `coef[k] · pooled[k, ·]` into row bin `rows[k] · rb / n_rows` of `out` (`[rb·cb]`).
pub fn scatter_sparse(
    out: &mut [f32],
    pooled: &[f32],
    rows: &[u32],
    coefs: &[f32],
    n_rows: usize,
    rb: usize,
    cb: usize,
) {
    for (k, (&row, &coef)) in rows.iter().zip(coefs).enumerate() {
        let bin = row as usize * rb / n_rows.max(1);
        let dst = &mut out[bin * cb..(bin + 1) * cb];
        for (d, p) in dst.iter_mut().zip(&pooled[k * cb..(k + 1) * cb]) {
            *d += coef * p;
        }
    }
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn divisors_and_bin_choice() {
        assert_eq!(largest_divisor_at_most(3072, 32), 32);
        assert_eq!(largest_divisor_at_most(1000, 33), 25);
        assert_eq!(largest_divisor_at_most(7, 3), 1);
        assert_eq!(largest_divisor_at_most(5, 0), 1);
        // 1024 × 2048 px rectangle at 32 px/bin → 32 col bins, 64 row bins.
        assert_eq!(
            choose_bins(2048, 1024, Some((1024.0, 2048.0)), 32, false),
            (64, 32)
        );
        // Sparse rows: one bin per canvas px of height, capped by rows.
        assert_eq!(
            choose_bins(151_936, 1024, Some((1024.0, 600.0)), 32, true),
            (600, 32)
        );
        assert_eq!(choose_bins(10, 8, Some((8.0, 600.0)), 32, true), (10, 1));
    }

    #[test]
    fn dense_bins_match_brute_force() {
        let dev = Device::Cpu;
        let (out, inn, rb, cb) = (6usize, 8usize, 3usize, 4usize);
        let wv: Vec<f32> = (0..out * inn)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) / 3.0)
            .collect();
        let xv: Vec<f32> = (0..inn).map(|j| (j as f32 - 3.5) / 2.0).collect();
        let dv: Vec<f32> = (0..out).map(|i| (i as f32 * 0.7).sin()).collect();
        let w = Tensor::from_vec(wv.clone(), (out, inn), &dev).unwrap();
        let x = Tensor::from_vec(xv.clone(), inn, &dev).unwrap();
        let d = Tensor::from_vec(dv.clone(), out, &dev).unwrap();
        let got = Binner::default()
            .dense(&w, &x, &d, rb, cb)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut want = vec![0f32; rb * cb];
        for i in 0..out {
            for j in 0..inn {
                want[(i / (out / rb)) * cb + j / (inn / cb)] += wv[i * inn + j] * xv[j] * dv[i];
            }
        }
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-5, "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn sparse_rows_pool_and_share_bins() {
        let dev = Device::Cpu;
        let (rows, inn, cb) = (10usize, 4usize, 2usize);
        let w = Tensor::arange(0f32, (rows * inn) as f32, &dev)
            .unwrap()
            .reshape((rows, inn))
            .unwrap();
        let v = Tensor::new(&[1f32, 2.0, 3.0, 4.0], &dev).unwrap();
        let picked = [7u32, 8];
        let pooled = pool_rows(&w, &picked, &v, cb)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // row 7 = [28,29,30,31]·[1,2,3,4] pooled in pairs: [28+58, 90+124]
        assert_eq!(&pooled[..2], &[86.0, 214.0]);
        let mut out = vec![0f32; 3 * cb];
        // 10 rows into 3 bins: rows 7 and 8 both land in bin 2 (7·3/10 = 2, 8·3/10 = 2).
        scatter_sparse(&mut out, &pooled, &picked, &[1.0, -1.0], rows, 3, cb);
        assert_eq!(&out[..4], &[0.0; 4]);
        assert_eq!(out[4], 86.0 - (32.0 + 66.0));
    }
}
