//! Recording one token's forward pass (see `kernels/` for each kernel).

use super::ctx::{Buf, Enc, Gpu, K};
use super::{WgpuEngine, MIX_CHUNK};

/// Rows per `gemv` / `gemv_glu` workgroup.
const GEMV_ROWS: usize = 8;

pub(super) fn u(n: usize) -> u32 {
    n as u32
}

pub(super) fn f(x: f64) -> u32 {
    (x as f32).to_bits()
}

/// Workgroups of `size` threads covering `n`.
pub(super) fn cover(n: usize, size: usize) -> u32 {
    n.div_ceil(size) as u32
}

impl WgpuEngine {
    /// `y[off..] = W x (+ b) (+ res)` over the `rows` rows of `w`.
    #[allow(clippy::too_many_arguments)]
    fn gemv(
        &self,
        e: &mut Enc,
        w: &Buf,
        rows: usize,
        x: &Buf,
        b: Option<&Buf>,
        res: Option<&Buf>,
        y: &Buf,
        cols: usize,
    ) {
        let flags = u32::from(b.is_some()) | u32::from(res.is_some()) << 1;
        // Absent operands bind x, which the flags then leave unread.
        let bufs = [w, x, b.unwrap_or(x), res.unwrap_or(x), y];
        let groups = Gpu::grid(rows.div_ceil(GEMV_ROWS));
        self.gpu
            .dispatch(e, K::Gemv, &bufs, &[u(rows), u(cols), flags, 0], groups);
    }

    /// `out[h] = scale · Σ_t A[h, t] M[t, kv head of h]` over the first `T`
    /// positions (`attn` = T, head_dim, rep, KV row length, A row stride, scale).
    pub(super) fn attn_mix(&self, e: &mut Enc, a: &Buf, m: &Buf, out: &Buf, attn: &[u32; 6]) {
        let (c, len) = (&self.cfg, attn[0] as usize);
        let (n, chunks) = (c.n_heads * c.head_dim, len.div_ceil(MIX_CHUNK));
        let dst = if chunks == 1 { out } else { &self.s.mix };
        let mut params = attn.to_vec();
        params.extend([u(MIX_CHUNK), u(c.n_heads)]);
        self.gpu.dispatch(
            e,
            K::AttnMix,
            &[a, m, dst],
            &params,
            (u(chunks), u(c.n_heads)),
        );
        if chunks > 1 {
            self.gpu.dispatch(
                e,
                K::AttnMixReduce,
                &[&self.s.mix, out],
                &[u(n), u(chunks)],
                (cover(n, 256), 1),
            );
        }
    }

    /// Record `token` at position `pos`: append its key and value to the
    /// cache and save every layer's inputs; with `logits`, also the final norm
    /// and the unembedding.
    pub(super) fn encode_forward(&self, e: &mut Enc, token: u32, pos: usize, logits: bool) {
        let (c, s, w, gpu) = (&self.cfg, &self.s, &self.w, &self.gpu);
        let (h, d, nh, nkv) = (c.hidden, c.head_dim, c.n_heads, c.n_kv_heads);
        let (qd, kvd, inter, len) = (nh * d, nkv * d, c.intermediate, pos + 1);
        let eps = f(c.rms_eps);
        let norm = |e: &mut Enc, x: &Buf, wt: &Buf, y: &Buf| {
            gpu.dispatch(e, K::RmsNorm, &[x, wt, y], &[u(h), eps], (1, 1))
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

        gpu.dispatch(
            e,
            K::EmbedRow,
            &[&w.embed, &s.xs[0]],
            &[u(h), token],
            (cover(h, 256), 1),
        );
        for (l, a) in s.layers.iter().enumerate() {
            let lw = &w.layers[l];
            norm(e, &s.xs[l], &lw.input_norm, &a.hn1);
            self.gemv(
                e,
                &lw.qkv,
                qd + 2 * kvd,
                &a.hn1,
                lw.qkv_bias.as_ref(),
                None,
                &a.qkv,
                h,
            );
            // Without Q/K norm the weights are unread; bind the RoPE table.
            let (qw, kw) = lw
                .qk_norm
                .as_ref()
                .map_or((&self.rope, &self.rope), |(q, k)| (q, k));
            let params = [
                u(nh),
                u(nkv),
                u(d),
                u(pos),
                eps,
                u32::from(lw.qk_norm.is_some()),
                u(qd),
                u(kvd),
            ];
            gpu.dispatch(
                e,
                K::QkRope,
                &[&a.qkv, qw, kw, &self.rope, &a.q_rot, &a.k, &a.v],
                &params,
                (u(nh + 2 * nkv), 1),
            );
            gpu.dispatch(
                e,
                K::AttnScores,
                &[&a.q_rot, &a.k, &a.probs],
                &attn,
                (cover(len, 64), u(nh)),
            );
            gpu.dispatch(
                e,
                K::AttnSoftmax,
                &[&a.probs],
                &[u(len), u(s.cap)],
                (u(nh), 1),
            );
            let unscaled = [attn[0], attn[1], attn[2], attn[3], attn[4], f(1.0)];
            self.attn_mix(e, &a.probs, &a.v, &a.attn, &unscaled);
            self.gemv(
                e,
                &lw.o,
                h,
                &a.attn,
                lw.o_bias.as_ref(),
                Some(&s.xs[l]),
                &a.mid,
                qd,
            );
            norm(e, &a.mid, &lw.post_norm, &a.hn2);
            gpu.dispatch(
                e,
                K::GemvGlu,
                &[&lw.gu, &a.hn2, &a.gu, &a.act],
                &[u(inter), u(h)],
                (cover(inter, GEMV_ROWS), 1),
            );
            self.gemv(
                e,
                &lw.down,
                h,
                &a.act,
                None,
                Some(&a.mid),
                &s.xs[l + 1],
                inter,
            );
        }
        if logits {
            norm(e, &s.xs[c.n_layers], &w.final_norm, &s.xu);
            self.gemv(e, &w.unembed, c.vocab, &s.xu, None, None, &s.logits, h);
        }
    }
}
