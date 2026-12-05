// Gradients of the current token's key and value (earlier cache entries are
// constants): gk[g, i] = scale * sum_{h in g} gs[h, T-1] q[h, i], and
// gqkv[voff + g d + i] = sum_{h in g} p[h, T-1] g_o[h, i].
// P: T, d, rep, stride, scale, voff. Threads (d, kv heads).

@group(0) @binding(0) var<storage, read> gs: array<f32>;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> go: array<f32>;
@group(0) @binding(4) var<storage, read_write> gk: array<f32>;
@group(0) @binding(5) var<storage, read_write> gqkv: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = p(1u);
    let i = gid.x;
    let g = gid.y;
    if (i >= d) {
        return;
    }
    let last = p(0u) - 1u;
    let rep = p(2u);
    let stride = p(3u);
    var ak = 0.0;
    var av = 0.0;
    for (var h = g * rep; h < (g + 1u) * rep; h++) {
        ak += gs[h * stride + last] * q[h * d + i];
        av += probs[h * stride + last] * go[h * d + i];
    }
    gk[g * d + i] = ak * pf(4u);
    gqkv[p(5u) + g * d + i] = av;
}
