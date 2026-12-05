// Attention's weighted sum over positions, in chunks of C positions so long
// contexts spread over many workgroups:
// out[c, h, i] = scale * sum_{t in chunk c} A[h, t] M[t, h / rep, i]
// (A: probabilities or score gradients, rows stride apart; M: cached values
// or keys). With one chunk this is the result; otherwise attn_mix_reduce sums
// the chunks. P: T, d, rep, kvd, stride, scale, C, nh. Workgroups (chunks, heads).

const WG: u32 = 128u;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> M: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let T = p(0u);
    let d = p(1u);
    let kvd = p(3u);
    let C = p(6u);
    let c = wid.x;
    let h = wid.y;
    let ar = h * p(4u);
    let mo = (h / p(2u)) * d;
    let t0 = c * C;
    let t1 = min(T, t0 + C);
    for (var i = tid; i < d; i += WG) {
        var acc = 0.0;
        for (var t = t0; t < t1; t++) {
            acc += A[ar + t] * M[t * kvd + mo + i];
        }
        out[(c * p(7u) + h) * d + i] = acc * pf(5u);
    }
}
