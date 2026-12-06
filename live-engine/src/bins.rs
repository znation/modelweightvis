//! Display bins: how each weight matrix's per-weight importance
//! `W_ij · x_j · δ_i` is summed into a coarse `rb × cb` grid.
//!
//! A bin's value is the net first-order effect of zeroing that block of
//! weights. Grids are sized from the tensor's rectangle in the viewer (about
//! `px_per_bin` canvas pixels per bin), with bin counts that divide the matrix
//! so every bin covers the same number of weights. Rows of the embedding and
//! unembedding are *sparse*: one token touches only its own rows, so those
//! grids use one bin per canvas pixel of height, rounded down.

/// Which part of the model a binned tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A linear layer; the index counts taps in forward order
    /// ([`crate::shapes::tap_shapes`] for each layer in turn).
    Dense(usize),
    /// The token embedding (one row per step).
    Embed,
    /// The unembedding (rows of the chosen token and the runner-up).
    Unembed,
    /// One routed expert's matrix (Qwen4): lit only on steps that route to it.
    Expert { layer: usize, expert: usize },
    /// Shard `k` of a table read a few rows per step (Qwen4's n-gram embedding).
    Gathered(usize),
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

    pub fn is_empty(&self) -> bool {
        self.len() == 0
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
}
