// The n-gram embedding's gate per stream i (one workgroup each), from the
// normed keys kn and queries qn (hc D each) and the value V = kv[hc D, hc D + D):
// s_i = kn_i . qn_i / sqrt(D), ŝ = sign(s) sqrt(max(|s|, 1e-6)),
// G[i D + d] = sigmoid(ŝ) V[d]; ps[i] = s_i (for the backward). P: D.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> kn: array<f32>;
@group(0) @binding(1) var<storage, read> qn: array<f32>;
@group(0) @binding(2) var<storage, read> kv: array<f32>;
@group(0) @binding(3) var<storage, read_write> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> ps: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let D = p(0u);
    let i = wid.x;
    let o = i * D;
    var acc = 0.0;
    for (var d = tid; d < D; d += WG) {
        acc += kn[o + d] * qn[o + d];
    }
    let s = wg_sum(acc, tid) * inverseSqrt(f32(D));
    let sh = sign(s) * sqrt(max(abs(s), 1e-6));
    let gt = sigmoid(sh);
    let vo = nw.x * D;
    for (var d = tid; d < D; d += WG) {
        G[o + d] = gt * kv[vo + d];
    }
    if (tid == 0u) {
        ps[i] = s;
    }
}
