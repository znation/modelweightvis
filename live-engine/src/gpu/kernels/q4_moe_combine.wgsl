// The MoE block's output: y[d] = sum_k w_k yk[k D + d] + sigmoid(front[so]) sh[d],
// with the routing weights w_k = route[ro + 16 + k]. P: D, count, ro, so.
// Threads: D.

@group(0) @binding(0) var<storage, read> yk: array<f32>;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<storage, read> front: array<f32>;
@group(0) @binding(3) var<storage, read> sh: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let D = p(0u);
    let d = g.x;
    if (d >= D) {
        return;
    }
    var acc = 0.0;
    for (var k = 0u; k < p(1u); k++) {
        acc += bitcast<f32>(route[p(2u) + 16u + k]) * yk[k * D + d];
    }
    y[d] = acc + sigmoid(front[p(3u)]) * sh[d];
}
