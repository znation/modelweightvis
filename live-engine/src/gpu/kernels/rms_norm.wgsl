// y = x / sqrt(mean(x^2) + eps) * w. P: n, eps. One workgroup.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let n = p(0u);
    var ss = 0.0;
    for (var i = tid; i < n; i += WG) {
        ss += x[i] * x[i];
    }
    let r = inverseSqrt(wg_sum(ss, tid) / f32(n) + pf(1u));
    for (var i = tid; i < n; i += WG) {
        y[i] = x[i] * r * w[i];
    }
}
