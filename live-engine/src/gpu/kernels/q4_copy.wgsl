// dst[doff + i] = src[soff + i] for i < n. P: n, soff, doff. Threads: n.

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= p(0u)) {
        return;
    }
    dst[p(2u) + i] = src[p(1u) + i];
}
