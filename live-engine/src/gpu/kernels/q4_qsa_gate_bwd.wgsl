// Backward of q4_qsa_gate from go (o's gradient): ga = go σ(gate) (attention
// output's gradient) and the gate rows of the stacked delta,
// dst[2 h hd + hd + d] = go attn σ (1 - σ). P: nh, hd. Threads: nh hd.

@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> attn: array<f32>;
@group(0) @binding(2) var<storage, read> proj: array<f32>;
@group(0) @binding(3) var<storage, read_write> ga: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let hd = p(1u);
    let i = g.x;
    if (i >= p(0u) * hd) {
        return;
    }
    let at = 2u * (i / hd) * hd + hd + i % hd;
    let s = sigmoid(proj[at]);
    ga[i] = go[i] * s;
    dst[at] = go[i] * attn[i] * s * (1.0 - s);
}
