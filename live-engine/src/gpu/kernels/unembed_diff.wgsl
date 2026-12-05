// g = U[a] - U[b]: the gradient of xu . (U[a] - U[b]) with respect to xu.
// P: n, a, b. Threads: n.

@group(0) @binding(0) var<storage, read> U: array<u32>;
@group(0) @binding(1) var<storage, read_write> g: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = p(0u);
    let i = gid.x;
    if (i >= n) {
        return;
    }
    let a = p(1u) * n + i;
    let b = p(2u) * n + i;
    g[i] = bf_at(U[a / 2u], a) - bf_at(U[b / 2u], b);
}
