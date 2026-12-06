// y = x / sqrt(mean(x^2) + eps) * w over each group of n elements: workgroup
// g normalises x[g n, (g + 1) n). The weight of element i of group g is
// w[g wstride + i] (wstride 0: one weight shared by every group).
// P: n, eps, wstride. One workgroup per group.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let n = p(0u);
    let o = wid.x * n;
    let wo = wid.x * p(2u);
    var ss = 0.0;
    for (var i = tid; i < n; i += WG) {
        ss += x[o + i] * x[o + i];
    }
    let r = inverseSqrt(wg_sum(ss, tid) / f32(n) + pf(1u));
    for (var i = tid; i < n; i += WG) {
        y[o + i] = x[o + i] * r * w[wo + i];
    }
}
