// y = E[tok]. P: n, tok. Threads: n.

@group(0) @binding(0) var<storage, read> E: array<u32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p(0u);
    let i = g.x;
    if (i >= n) {
        return;
    }
    let e = p(1u) * n + i;
    y[i] = bf_at(E[e / 2u], e);
}
