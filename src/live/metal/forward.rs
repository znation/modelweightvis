//! Recording one token's forward pass (see `kernels.metal` for each kernel).

use super::gpu::{Arg, Buf, Enc, K};
use super::{MetalEngine, MIX_CHUNK};
use crate::live::model::TAPS_PER_LAYER;

/// Threads per threadgroup for kernels that reduce a whole row.
pub(super) const ROW_GROUP: usize = 256;
/// Threads per threadgroup for kernels that reduce one attention head.
pub(super) const HEAD_GROUP: usize = 64;
/// Weight rows per `gemv` threadgroup (one simdgroup each).
const GEMV_ROWS: usize = 8;

pub(super) fn u(n: usize) -> u32 {
    n as u32
}

pub(super) fn f(x: f64) -> u32 {
    (x as f32).to_bits()
}

impl MetalEngine {
    /// `ys[m] = W_m x (+ b_m) (+ res)` for up to three consecutive taps that
    /// read `x`, in one dispatch.
    fn gemv(&self, e: &Enc, taps: &[usize], x: &Buf, ys: &[Arg], res: Option<&Buf>) {
        let member = |i: usize| taps.get(i).copied().unwrap_or(taps[0]);
        let rows = |i: usize| taps.get(i).map_or(0, |&t| self.specs[t].rows);
        let total = rows(0) + rows(1) + rows(2);
        let (r1, r2) = match taps.len() {
            1 => (total, total),
            2 => (rows(0), total),
            _ => (rows(0), rows(0) + rows(1)),
        };
        let w = |i| self.w.mats[member(i)].arg();
        let b = |i| self.w.bias[member(i)].as_ref().unwrap_or(x).arg();
        let y = |i: usize| ys.get(i).copied().unwrap_or(ys[0]);
        let flags = u32::from(self.w.bias[taps[0]].is_some()) | u32::from(res.is_some()) << 1;
        let args = [
            w(0),
            w(1),
            w(2),
            x.arg(),
            b(0),
            b(1),
            b(2),
            res.unwrap_or(x).arg(),
            y(0),
            y(1),
            y(2),
        ];
        let params = [u(total), u(self.specs[taps[0]].cols), u(r1), u(r2), flags];
        e.groups(
            K::Gemv,
            &args,
            &params,
            total.div_ceil(GEMV_ROWS),
            32 * GEMV_ROWS,
        );
    }

    /// `out[h] = scale · Σ_t A[h, t] M[t, kv head of h]` over the first `T`
    /// positions (`attn` = T, head_dim, rep, KV row length, A row stride, scale).
    pub(super) fn attn_mix(&self, e: &Enc, a: &Buf, m: &Buf, out: &Buf, attn: &[u32; 6]) {
        let (c, len) = (&self.cfg, attn[0] as usize);
        let (n, chunks) = (c.n_heads * c.head_dim, len.div_ceil(MIX_CHUNK));
        let dst = if chunks == 1 { out } else { &self.s.mix };
        let mut params = attn.to_vec();
        params.extend([u(MIX_CHUNK), u(c.n_heads)]);
        e.groups2(
            K::AttnMix,
            &[a.arg(), m.arg(), dst.arg()],
            &params,
            (chunks, c.n_heads),
            c.head_dim,
        );
        if chunks > 1 {
            let args = [self.s.mix.arg(), out.arg()];
            e.threads(
                K::AttnMixReduce,
                &args,
                &[u(n), u(chunks)],
                (n, 1),
                ROW_GROUP,
            );
        }
    }

    /// Record `token` at position `pos`: append its key and value to the
    /// cache and save every layer's inputs; with `logits`, also the final norm
    /// and the unembedding.
    pub(super) fn encode_forward(&self, e: &Enc, token: u32, pos: usize, logits: bool) {
        let (c, s, w) = (&self.cfg, &self.s, &self.w);
        let (h, d, nh, nkv) = (c.hidden, c.head_dim, c.n_heads, c.n_kv_heads);
        let (kvd, inter, len) = (nkv * d, c.intermediate, pos + 1);
        let eps = f(c.rms_eps);
        let norm = |x: &Buf, wt: &Buf, y: &Buf| {
            e.groups(
                K::RmsNorm,
                &[x.arg(), wt.arg(), y.arg()],
                &[u(h), eps],
                1,
                ROW_GROUP,
            )
        };
        // T, head_dim, query heads per KV head, KV row length, P row stride, scale.
        let attn = [
            u(len),
            u(d),
            u(nh / nkv),
            u(kvd),
            u(s.cap),
            f((d as f64).powf(-0.5)),
        ];

        e.threads(
            K::EmbedRow,
            &[w.embed.arg(), s.xs[0].arg()],
            &[u(h), token],
            (h, 1),
            ROW_GROUP,
        );
        for (l, a) in s.layers.iter().enumerate() {
            let (t, norms) = (l * TAPS_PER_LAYER, &w.norms[l]);
            norm(&s.xs[l], &norms.input, &a.hn1);
            let qkv = [a.q_raw.arg(), a.k_raw.arg(), a.v.at(pos * kvd)];
            self.gemv(e, &[t, t + 1, t + 2], &a.hn1, &qkv, None);
            let (qw, kw) = norms
                .qk
                .as_ref()
                .map_or((&a.q_raw, &a.q_raw), |(q, k)| (q, k));
            let args = [
                a.q_raw.arg(),
                a.k_raw.arg(),
                qw.arg(),
                kw.arg(),
                self.rope.arg(),
                a.q_rot.arg(),
                a.k.at(pos * kvd),
            ];
            let params = [
                u(nh),
                u(nkv),
                u(d),
                u(pos),
                eps,
                u32::from(norms.qk.is_some()),
            ];
            e.groups(K::QkRope, &args, &params, nh + nkv, HEAD_GROUP);
            let qkp = [a.q_rot.arg(), a.k.arg(), a.probs.arg()];
            e.threads(K::AttnScores, &qkp, &attn, (len, nh), 32);
            e.groups(
                K::AttnSoftmax,
                &[a.probs.arg()],
                &[u(len), u(s.cap)],
                nh,
                ROW_GROUP,
            );
            let unscaled = [attn[0], attn[1], attn[2], attn[3], attn[4], f(1.0)];
            self.attn_mix(e, &a.probs, &a.v, &a.attn, &unscaled);
            self.gemv(e, &[t + 3], &a.attn, &[a.mid.arg()], Some(&s.xs[l]));
            norm(&a.mid, &norms.post, &a.hn2);
            let args = [
                w.mats[t + 4].arg(),
                w.mats[t + 5].arg(),
                a.hn2.arg(),
                a.gate.arg(),
                a.up.arg(),
                a.act.arg(),
            ];
            e.groups(
                K::GemvGlu,
                &args,
                &[u(inter), u(h)],
                inter.div_ceil(GEMV_ROWS),
                32 * GEMV_ROWS,
            );
            self.gemv(e, &[t + 6], &a.act, &[s.xs[l + 1].arg()], Some(&a.mid));
        }
        if logits {
            norm(&s.xs[c.n_layers], &w.final_norm, &s.xu);
            let (un, xu, y) = (w.unembed.arg(), s.xu.arg(), s.logits.arg());
            let args = [un, un, un, xu, xu, xu, xu, xu, y, y, y];
            let params = [u(c.vocab), u(h), u(c.vocab), u(c.vocab), 0];
            e.groups(
                K::Gemv,
                &args,
                &params,
                c.vocab.div_ceil(GEMV_ROWS),
                32 * GEMV_ROWS,
            );
        }
    }
}
