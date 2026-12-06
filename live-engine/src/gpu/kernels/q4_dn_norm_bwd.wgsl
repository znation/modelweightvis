// Backward of q4_dn_norm per value head h, from gr (gradient of r):
// with ρ = 1 / sqrt(mean(o²) + eps), n = ρ o, y = w n, σ = sigmoid(Z):
//   dst[zd + h vd + j] = gr y σ (1 - σ)            (Z's rows of in_proj),
//   go[h vd + j] = ρ gn - o ρ³ (o . gn) / vd, gn = gr σ w.
// P: vd, eps, oo, zo, zd.

const WG: u32 = 128u;

@group(0) @binding(0) var<storage, read> gr: array<f32>;
@group(0) @binding(1) var<storage, read> act: array<f32>;
@group(0) @binding(2) var<storage, read> proj: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> go: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let vd = p(0u);
    let h = wid.x;
    let o = p(2u) + h * vd;
    let z = p(3u) + h * vd;
    var ss = 0.0;
    var dt = 0.0;
    for (var j = tid; j < vd; j += WG) {
        let oj = act[o + j];
        let gn = gr[h * vd + j] * sigmoid(proj[z + j]) * w[j];
        ss += oj * oj;
        dt += oj * gn;
    }
    ss = wg_sum(ss, tid);
    dt = wg_sum(dt, tid);
    let rs = inverseSqrt(ss / f32(vd) + pf(1u));
    let c3 = rs * rs * rs / f32(vd) * dt;
    for (var j = tid; j < vd; j += WG) {
        let oj = act[o + j];
        let s = sigmoid(proj[z + j]);
        let g = gr[h * vd + j];
        let y = w[j] * oj * rs;
        dst[p(4u) + h * vd + j] = g * y * s * (1.0 - s);
        go[h * vd + j] = rs * g * s * w[j] - c3 * oj;
    }
}
