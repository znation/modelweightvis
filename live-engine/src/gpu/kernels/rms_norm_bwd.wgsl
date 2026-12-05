// Backward of rms_norm: v = r w gy - x r^3 / n sum(w gy x), with
// r = 1 / sqrt(mean(x^2) + eps); gx = v, or gx += v when acc.
// P: n, eps, acc. One workgroup.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> gy: array<f32>;
@group(0) @binding(3) var<storage, read_write> gx: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let n = p(0u);
    var ss = 0.0;
    var dt = 0.0;
    for (var i = tid; i < n; i += WG) {
        let xi = x[i];
        ss += xi * xi;
        dt += w[i] * gy[i] * xi;
    }
    ss = wg_sum(ss, tid);
    dt = wg_sum(dt, tid);
    let r = inverseSqrt(ss / f32(n) + pf(1u));
    let c = r * r * r / f32(n) * dt;
    let acc = p(2u) != 0u;
    for (var i = tid; i < n; i += WG) {
        let v = r * w[i] * gy[i] - c * x[i];
        gx[i] = select(v, gx[i] + v, acc);
    }
}
