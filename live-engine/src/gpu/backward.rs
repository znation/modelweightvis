//! Recording the backward pass and the bins (see `kernels/`).
//!
//! The target is `xu · (U[next] − U[runner_up])`. Walking the layers in
//! reverse, `gx` holds the gradient with respect to the residual stream; each
//! group of linear layers turns its output gradient `δ` into its input
//! gradient and its bins in [`WgpuEngine::lin_bwd`]. Cached keys and values
//! of earlier tokens are constants, as in the candle model.

use super::ctx::{Buf, Enc, K};
use super::forward::{cover, f, u};
use super::{LinGroup, WgpuEngine};
use crate::step::sparse_cbs;

impl WgpuEngine {
    /// A group's backward from its output gradient `delta` and forward input
    /// `x`: `g = Wᵀ δ` (or, with `glu` = gate|up, the gradients with respect
    /// to gate and up when `x` is `silu(gate) · up`), and its bins.
    #[allow(clippy::too_many_arguments)]
    fn lin_bwd(
        &self,
        e: &mut Enc,
        grp: &LinGroup,
        w: &Buf,
        delta: &Buf,
        x: &Buf,
        g: &Buf,
        glu: Option<&Buf>,
    ) {
        let (gpart, bq) = (&self.s.gpart, &self.s.bq);
        self.gpu.dispatch(
            e,
            K::LinBwdPartial,
            &[w, delta, x, gpart, bq],
            &[u(grp.inn), u(grp.chunk), u(grp.chunks)],
            (cover(grp.inn, 128), u(grp.tiles())),
        );
        let mut params = vec![
            u(grp.inn),
            u(grp.tiles()),
            u32::from(glu.is_some()),
            u(grp.segs.len()),
            u(grp.bins_at),
        ];
        params.extend(grp.segs.iter().flatten());
        // Without glu the gate|up array is unread; bind x.
        self.gpu.dispatch(
            e,
            K::LinBwdReduce,
            &[gpart, bq, g, &self.out, glu.unwrap_or(x)],
            &params,
            (cover(grp.inn / 4 + grp.bins, 256), 1),
        );
    }

    /// Record the backward of the token just run forward at `pos`.
    pub(super) fn encode_backward(
        &self,
        e: &mut Enc,
        token: u32,
        pos: usize,
        next: u32,
        runner_up: u32,
    ) {
        let (c, s, w, gpu) = (&self.cfg, &self.s, &self.w, &self.gpu);
        let (h, d, nh, nkv) = (c.hidden, c.head_dim, c.n_heads, c.n_kv_heads);
        let (qd, kvd, len) = (nh * d, nkv * d, pos + 1);
        let eps = f(c.rms_eps);
        let scale = f((d as f64).powf(-0.5));
        // out (+)= rms_norm backward.
        let norm_bwd = |e: &mut Enc, x: &Buf, wt: &Buf, gy: &Buf, out: &Buf, acc: bool| {
            gpu.dispatch(
                e,
                K::RmsNormBwd,
                &[x, wt, gy, out],
                &[u(h), eps, u32::from(acc)],
                (1, 1),
            )
        };

        gpu.dispatch(
            e,
            K::UnembedDiff,
            &[&w.unembed, &s.g_xu],
            &[u(h), next, runner_up],
            (cover(h, 256), 1),
        );
        norm_bwd(e, &s.xs[c.n_layers], &w.final_norm, &s.g_xu, &s.gx, false);
        for l in (0..c.n_layers).rev() {
            let (a, lw) = (&s.layers[l], &w.layers[l]);
            let [qkv, o, gate_up, down] = &self.groups[4 * l..4 * l + 4] else {
                unreachable!()
            };
            // MLP: down (through silu · up), then gate and up together.
            self.lin_bwd(e, down, &lw.down, &s.gx, &a.act, &s.g_gu, Some(&a.gu));
            self.lin_bwd(e, gate_up, &lw.gu, &s.g_gu, &a.hn2, &s.g_hn, None);
            norm_bwd(e, &a.mid, &lw.post_norm, &s.g_hn, &s.gx, true);

            // Attention: o, scores, the query and this token's key and value,
            // then RoPE and Q/K norm, then q, k and v together.
            self.lin_bwd(e, o, &lw.o, &s.gx, &a.attn, &s.g_attn, None);
            let attn = [u(len), u(d), u(nh / nkv), u(kvd), u(s.cap), scale];
            gpu.dispatch(
                e,
                K::AttnBwdScores,
                &[&s.g_attn, &a.v, &a.probs, &a.attn, &s.gs],
                &attn[..5],
                (cover(len, 64), u(nh)),
            );
            self.attn_mix(e, &s.gs, &a.k, &s.g_q, &attn);
            gpu.dispatch(
                e,
                K::AttnBwdKv,
                &[&s.gs, &a.probs, &a.q_rot, &s.g_attn, &s.g_k, &s.g_qkv],
                &[u(len), u(d), u(nh / nkv), u(s.cap), scale, u(qd + kvd)],
                (cover(d, 64), u(nkv)),
            );
            let (qw, kw) = lw
                .qk_norm
                .as_ref()
                .map_or((&self.rope, &self.rope), |(q, k)| (q, k));
            gpu.dispatch(
                e,
                K::QkRopeBwd,
                &[&s.g_q, &s.g_k, &a.qkv, qw, kw, &self.rope, &s.g_qkv],
                &[
                    u(nh),
                    u(nkv),
                    u(d),
                    u(pos),
                    eps,
                    u32::from(lw.qk_norm.is_some()),
                    u(qd),
                ],
                (u(nh + nkv), 1),
            );
            self.lin_bwd(e, qkv, &lw.qkv, &s.g_qkv, &a.hn1, &s.g_hn, None);
            norm_bwd(e, &s.xs[l], &lw.input_norm, &s.g_hn, &s.gx, true);
        }

        // gx is now the embedding output's gradient. Pool the touched sparse rows.
        let (embed_cb, unembed_cb) = sparse_cbs(&self.specs);
        gpu.dispatch(
            e,
            K::PoolRows,
            &[&w.embed, &s.gx, &self.out],
            &[u(h), u(embed_cb), u(self.embed_at), token],
            (cover(embed_cb, 64), 1),
        );
        gpu.dispatch(
            e,
            K::PoolRows,
            &[&w.unembed, &s.xu, &self.out],
            &[u(h), u(unembed_cb), u(self.unembed_at), next, runner_up],
            (cover(unembed_cb, 64), 2),
        );
    }
}
