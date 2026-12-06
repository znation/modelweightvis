// QSA's output gate: o[h hd + d] = attn[h hd + d] sigmoid(gate), the gate
// being the second half of head h's q_proj rows (proj[2 h hd + hd + d]).
// P: nh, hd. Threads: nh hd.

@group(0) @binding(0) var<storage, read> attn: array<f32>;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let hd = p(1u);
    let i = g.x;
    if (i >= p(0u) * hd) {
        return;
    }
    let h = i / hd;
    o[i] = attn[i] * sigmoid(proj[2u * h * hd + hd + i % hd]);
}
