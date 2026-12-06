// Backward of X_i += λ_i y over the streams, given gX (the gradient with
// respect to the updated streams): gy[d] = sum_i λ_i gX[i D + d] and
// gl[i] = gX_i . y, with λ = sl[lo, lo + hc). P: D, hc, lo. One workgroup.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> gX: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> sl: array<f32>;
@group(0) @binding(3) var<storage, read_write> gy: array<f32>;
@group(0) @binding(4) var<storage, read_write> gl: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let D = p(0u);
    let hc = p(1u);
    let lo = p(2u);
    for (var d = tid; d < D; d += WG) {
        var acc = 0.0;
        for (var i = 0u; i < hc; i++) {
            acc += sl[lo + i] * gX[i * D + d];
        }
        gy[d] = acc;
    }
    for (var i = 0u; i < hc; i++) {
        var acc = 0.0;
        for (var d = tid; d < D; d += WG) {
            acc += gX[i * D + d] * y[d];
        }
        let s = wg_sum(acc, tid);
        if (tid == 0u) {
            gl[i] = s;
        }
    }
}
