//! The n-gram embedding's row ids, hashed on the host (docs/qwen4-decode-spec.md
//! §4.2): 64-bit multiply-XOR of the current and previous two token ids, one
//! row per head modulo a per-head prime. The table itself stays in the
//! memory-mapped checkpoint; each token reads its rows from there.

use anyhow::{ensure, Context};

use super::ckpt::{Checkpoint, Dt, TensorRef};

/// The hashing constants and the table's shards, from the checkpoint.
pub struct Ngram {
    mult: [i64; 3],
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    eos: i64,
    /// Shards in numeric order (`shard_2` before `shard_11`), each `rows` long.
    shards: Vec<TensorRef>,
    /// Shard tensor names, in the same order.
    pub names: Vec<String>,
    pub rows: usize,
    pub dim: usize,
    /// Dequantization scale of an e4m3 table (1 otherwise).
    scale: f32,
}

impl Ngram {
    /// `base` is the module path, e.g. `model.language_model.layers.1.ple.ple_embedding`.
    pub fn load(ck: &Checkpoint, base: &str, heads: usize, eos: u32) -> anyhow::Result<Self> {
        let mult = ck.i64s(&format!("{base}.layer_multipliers"))?;
        let offsets = ck.i64s(&format!("{base}.ngram_heads_offsets"))?;
        let sizes = ck.i64s(&format!("{base}.ngram_heads_vocab_sizes"))?;
        ensure!(mult.len() == 3, "{base}: expected 3 layer multipliers");
        ensure!(
            offsets.len() == heads && sizes.len() == heads,
            "{base}: expected {heads} n-gram heads"
        );
        let prefix = format!("{base}.ngram_embedding.shard_");
        let mut found: Vec<(usize, String)> = ck
            .tensors
            .keys()
            .filter_map(|n| {
                let k = n.strip_prefix(&prefix)?.strip_suffix(".weight")?;
                Some((k.parse().ok()?, n.clone()))
            })
            .collect();
        found.sort();
        ensure!(!found.is_empty(), "the checkpoint has no {prefix}*");
        ensure!(
            found.iter().enumerate().all(|(i, (k, _))| i == *k),
            "{prefix}*: shards are not numbered 0..{}",
            found.len()
        );
        let shards: Vec<TensorRef> = found
            .iter()
            .map(|(_, n)| ck.get(n).cloned())
            .collect::<anyhow::Result<_>>()?;
        let (rows, dim) = (shards[0].shape[0], shards[0].shape[1]);
        ensure!(
            shards.iter().all(|s| s.shape == [rows, dim]),
            "{prefix}*: shards of different shapes"
        );
        let scale = if shards[0].dt == Dt::F8E4M3 {
            let s = ck
                .f32s(&format!("{base}.ngram_embedding.weight_scale"))
                .context("an FP8 n-gram table needs its weight_scale")?;
            s[0]
        } else {
            1.0
        };
        let total = rows as i64 * shards.len() as i64;
        ensure!(
            offsets.iter().zip(&sizes).all(|(o, s)| o + s <= total),
            "{base}: n-gram heads reach past the table"
        );
        Ok(Self {
            mult: [mult[0], mult[1], mult[2]],
            offsets,
            sizes,
            eos: eos as i64,
            shards,
            names: found.into_iter().map(|(_, n)| n).collect(),
            rows,
            dim,
            scale,
        })
    }

    /// The table rows of the current token `x0` after the context `(c2, c1)`
    /// (the previous two ids, `eos` before the sequence): bigram heads, then
    /// trigram heads.
    pub fn rows_for(&self, c2: u32, c1: u32, x0: u32) -> Vec<usize> {
        // A context at or before the latest eos is replaced by eos.
        let x1 = c1 as i64;
        let x2 = if x1 == self.eos { self.eos } else { c2 as i64 };
        let h2 = (x0 as i64).wrapping_mul(self.mult[0]) ^ x1.wrapping_mul(self.mult[1]);
        let h3 = h2 ^ x2.wrapping_mul(self.mult[2]);
        let half = self.sizes.len() / 2;
        (0..self.sizes.len())
            .map(|j| {
                let h = if j < half { h2 } else { h3 };
                (h.rem_euclid(self.sizes[j]) + self.offsets[j]) as usize
            })
            .collect()
    }

    /// Global row `r` (dequantized) into `out` (`dim` values).
    pub fn read(&self, ck: &Checkpoint, r: usize, out: &mut [f32]) {
        ck.row(&self.shards[r / self.rows], r % self.rows, self.scale, out);
    }
}
