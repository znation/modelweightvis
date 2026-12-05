// out[off + k cb + c] = sum_{j in column bin c} W[row_k, j] v[j], for the
// selected rows row_0 (and row_1). P: n, cb, off, row_0, row_1.
// Threads (cb, rows).

@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p(0u);
    let cb = p(1u);
    let c = g.x;
    let k = g.y;
    if (c >= cb) {
        return;
    }
    let w = n / cb;
    let base = p(3u + k) * n + c * w;
    var s = 0.0;
    for (var j = 0u; j < w; j++) {
        let e = base + j;
        s += bf_at(W[e / 2u], e) * v[c * w + j];
    }
    out[p(2u) + k * cb + c] = s;
}
