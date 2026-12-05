// gs[h, t] = p[h, t] (g_o . V_t - g_o . o_h): the gradient with respect to the
// (scaled) scores, where g_o . o_h = sum_t' p[h, t'] g_o . V_t'.
// P: T, d, rep, kvd, stride. Threads (T, heads).

@group(0) @binding(0) var<storage, read> go: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> probs: array<f32>;
@group(0) @binding(3) var<storage, read> o: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> gs: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let T = p(0u);
    let t = g.x;
    let h = g.y;
    if (t >= T) {
        return;
    }
    let d4 = p(1u) / 4u;
    let ho = h * d4;
    let vo = t * (p(3u) / 4u) + (h / p(2u)) * d4;
    var acc = 0.0;
    for (var i = 0u; i < d4; i++) {
        acc += dot(go[ho + i], V[vo + i] - o[ho + i]);
    }
    let at = h * p(4u) + t;
    gs[at] = probs[at] * acc;
}
