// out[j] = sum over chunks of part[c, j], for j < n. P: n, chunks. Threads: n.

@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p(0u);
    let j = g.x;
    if (j >= n) {
        return;
    }
    var acc = 0.0;
    for (var c = 0u; c < p(1u); c++) {
        acc += part[c * n + j];
    }
    out[j] = acc;
}
