// s[h, t] = scale * q_h . K[t, h / rep] for t < T.
// P: T, d, rep, kvd, stride, scale. Threads (T, heads).

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> K: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> s: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let T = p(0u);
    let t = g.x;
    let h = g.y;
    if (t >= T) {
        return;
    }
    let d4 = p(1u) / 4u;
    let qo = h * d4;
    let ko = t * (p(3u) / 4u) + (h / p(2u)) * d4;
    var acc = 0.0;
    for (var i = 0u; i < d4; i++) {
        acc += dot(q[qo + i], K[ko + i]);
    }
    s[h * p(4u) + t] = acc * pf(5u);
}
