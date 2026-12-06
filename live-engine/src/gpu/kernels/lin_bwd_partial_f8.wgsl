// lin_bwd_partial for an e4m3 weight with block scales: W packs four bytes
// per word, and element (row, col) is scaled by sc[soff + (row / br) nb +
// col / bc], row counted from the matrix at woff. P: n, R, chunks, woff
// (words), doff, xoff (vec4s), soff, br, bc, nb.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<f32>;
@group(0) @binding(2) var<storage, read> delta: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> gpart: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bq: array<f32>;

var<workgroup> sh: array<vec4<f32>, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let n4 = p(0u) / 4u;
    let R = p(1u);
    let nk = p(2u);
    let lane = tid % 32u;
    let sg = tid / 32u;
    let j = wid.x * 32u + lane;
    let k = wid.y * 8u + sg;
    var acc = vec4<f32>(0.0);
    if (j < n4 && k < nk) {
        let w0 = p(3u) + k * R * n4 + j;
        let d0 = p(4u) + k * R;
        let bc4 = p(8u) / 4u;
        for (var i = 0u; i < R; i++) {
            let row = k * R + i;
            let s = sc[p(6u) + (row / p(7u)) * p(9u) + j / bc4];
            acc += delta[d0 + i] * s * e4m3x4(W[w0 + i * n4]);
        }
        bq[k * n4 + j] = dot(acc, x[p(5u) + j]);
    }
    sh[tid] = acc;
    workgroupBarrier();
    if (sg == 0u && j < n4) {
        var s = vec4<f32>(0.0);
        for (var t = 0u; t < 8u; t++) {
            s += sh[t * 32u + lane];
        }
        gpart[wid.y * n4 + j] = s;
    }
}
