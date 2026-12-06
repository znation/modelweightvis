// out[off + d] = sum_i gX[i D + d]: the embedding's gradient from the
// gradients of the streams it was copied into. P: D, hc, off. Threads: D.

@group(0) @binding(0) var<storage, read> gX: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let D = p(0u);
    let d = g.x;
    if (d >= D) {
        return;
    }
    var acc = 0.0;
    for (var i = 0u; i < p(1u); i++) {
        acc += gX[i * D + d];
    }
    out[p(2u) + d] = acc;
}
