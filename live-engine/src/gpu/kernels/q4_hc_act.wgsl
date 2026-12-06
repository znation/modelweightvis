// A hyper-connection's activations from ac = [W_down x̂; W_inj x̂]:
// sl[i] = silu(ac[i] / hc) for i < rank, and, with inject, the stream
// weights sl[rank + j] = 2 sigmoid(ac[rank + j] / hc) for j < hc.
// P: rank, hc, inject. Threads: rank + hc.

@group(0) @binding(0) var<storage, read> ac: array<f32>;
@group(0) @binding(1) var<storage, read_write> sl: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let rank = p(0u);
    let hc = f32(p(1u));
    let i = g.x;
    if (i < rank) {
        sl[i] = silu(ac[i] / hc);
    } else if (p(2u) != 0u && i < rank + p(1u)) {
        sl[i] = 2.0 * sigmoid(ac[i] / hc);
    }
}
