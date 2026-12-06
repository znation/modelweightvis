// A hyper-connection's backward, second part: the W_down rows of the stacked
// delta from gs (W_up's input gradient): dst[k] = gs[k] silu'(ac[k] / hc) / hc.
// P: rank, hc. Threads: rank.

@group(0) @binding(0) var<storage, read> gs: array<f32>;
@group(0) @binding(1) var<storage, read> ac: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let k = g.x;
    if (k >= p(0u)) {
        return;
    }
    let fh = f32(p(1u));
    dst[k] = gs[k] * silu_d(ac[k] / fh) / fh;
}
