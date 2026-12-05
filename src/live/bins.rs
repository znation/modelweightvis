//! Candle-side binning for the CPU engine: each weight matrix's per-weight
//! importance `W_ij · x_j · δ_i` summed into its display grid on the device.
//! Bin sizing ([`choose_bins`], [`TensorBins`]) is shared with the GPU engine
//! in [`live_engine::bins`].

use std::collections::HashMap;

use candle_core::{DType, Result, Tensor, D};

pub use live_engine::bins::*;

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

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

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
