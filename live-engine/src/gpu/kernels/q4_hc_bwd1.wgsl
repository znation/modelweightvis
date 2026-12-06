// A hyper-connection's backward, first part, from gm (block input gradient)
// and gl (stream-weight gradients): with U = u = sigmoid(z) and x̂ = xh,
//   gz[i D + d] = gm[d] x̂ / hc · U (1 - U)   (the input of W_up's backward),
//   gxh[i D + d] = gm[d] U / hc              (x̂'s direct gradient),
// and, with inject, the W_inj rows of the stacked delta:
//   dst[rank + j] = gl[j] · 2 σ'(ac[rank + j] / hc) / hc.
// P: D, hc, rank, inject. Threads: hc D + hc.

@group(0) @binding(0) var<storage, read> gm: array<f32>;
@group(0) @binding(1) var<storage, read> gl: array<f32>;
@group(0) @binding(2) var<storage, read> xh: array<f32>;
@group(0) @binding(3) var<storage, read> u: array<f32>;
@group(0) @binding(4) var<storage, read> ac: array<f32>;
@group(0) @binding(5) var<storage, read_write> gz: array<f32>;
@group(0) @binding(6) var<storage, read_write> gxh: array<f32>;
@group(0) @binding(7) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let D = p(0u);
    let hc = p(1u);
    let n = g.x;
    let fh = f32(hc);
    if (n < hc * D) {
        let U = u[n];
        let gmd = gm[n % D];
        gz[n] = gmd * xh[n] / fh * U * (1.0 - U);
        gxh[n] = gmd * U / fh;
    } else if (p(3u) != 0u && n < hc * D + hc) {
        let j = n - hc * D;
        let rank = p(2u);
        let s = sigmoid(ac[rank + j] / fh);
        dst[rank + j] = gl[j] * 2.0 * s * (1.0 - s) / fh;
    }
}
