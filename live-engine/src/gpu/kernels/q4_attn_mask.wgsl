// Mask the scores of positions in unselected complete index groups:
// s[h stride + t] = -inf when t / ratio < C and sel[t / ratio] == 0.
// P: T, stride, C, ratio. Threads (T, heads).

@group(0) @binding(0) var<storage, read> sel: array<u32>;
@group(0) @binding(1) var<storage, read_write> s: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= p(0u)) {
        return;
    }
    let gr = t / p(3u);
    if (gr < p(2u) && sel[gr] == 0u) {
        s[g.y * p(1u) + t] = -3.402823e38;
    }
}
