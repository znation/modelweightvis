// Finish a group's backward. P: n (columns), tiles, flags (1: glu, 2: acc),
// segments, bins_off, goff, guoff (vec4 offsets of g and gu), then per
// segment (member): first chunk, chunks per bin row, rb, cb.
// Threads [0, n / 4) sum the tiles' gpart into the input gradient W^T delta,
// four columns each, and write it to g; with glu, it is the gradient of
// act = silu(gate) * up (gu = [gate; up]), and they write the gradients with
// respect to gate (g[0, n)) and up (g[n, 2 n)) instead. With acc, g is added to.
// Threads [n / 4, n / 4 + bins) write each segment's bins in turn, from
// bins_off: bins[r, c] = the sum of bq over bin row r's chunks and bin column
// c's quads = sum_{i in r, j in c} delta_i W_ij x_j.

@group(0) @binding(0) var<storage, read> gpart: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> bq: array<f32>;
@group(0) @binding(2) var<storage, read_write> g: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> bins: array<f32>;
@group(0) @binding(4) var<storage, read> gu: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n4 = p(0u) / 4u;
    let id = gid.x;
    if (id < n4) {
        var s = vec4<f32>(0.0);
        for (var b = 0u; b < p(1u); b++) {
            s += gpart[b * n4 + id];
        }
        let go = p(5u);
        if ((p(2u) & 1u) != 0u) {
            let x = gu[p(6u) + id];
            let u = gu[p(6u) + n4 + id];
            let sg = 1.0 / (1.0 + exp(-x));
            g[go + id] = s * u * sg * (1.0 + x * (1.0 - sg));
            g[go + n4 + id] = s * x * sg;
        } else if ((p(2u) & 2u) != 0u) {
            g[go + id] += s;
        } else {
            g[go + id] = s;
        }
        return;
    }
    var b = id - n4;
    for (var t = 0u; t < p(3u); t++) {
        let q = 7u + 4u * t;
        let kpr = p(q + 1u);
        let cb = p(q + 3u);
        let count = p(q + 2u) * cb;
        if (b < count) {
            let r = b / cb;
            let wq = n4 / cb;
            let q0 = (b % cb) * wq;
            var s = 0.0;
            let k0 = p(q) + r * kpr;
            for (var k = k0; k < k0 + kpr; k++) {
                let row = k * n4 + q0;
                for (var c = 0u; c < wq; c++) {
                    s += bq[row + c];
                }
            }
            bins[p(4u) + id - n4] = s;
            return;
        }
        b -= count;
    }
}
