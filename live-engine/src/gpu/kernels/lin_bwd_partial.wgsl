// The one pass over a group of linear layers' weights in the backward (the
// members that read the same input, stacked by rows in W; delta covers all
// their rows). Rows are cut into chunks of R; a workgroup is eight lanes-of-32
// on a tile of 8 chunks x 128 columns: group s sums chunk k = 8 * tile + s,
// each lane four columns,
//   acc[j] = sum_{i in chunk k} delta_i W[i, j].
// Writes the input-gradient partial gpart[tile, j] = sum of the tile's eight
// acc[j], and the bin partial bq[k, j / 4] = sum over the lane's four columns
// of x_j acc[j]. P: n (columns), R, chunks, then offsets: W from vec2 woff,
// delta from doff, x from vec4 xoff. Workgroups (ceil(n / 128), tiles).

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gpart: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> bq: array<f32>;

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
        for (var i = 0u; i < R; i++) {
            acc += delta[d0 + i] * bf4(W[w0 + i * n4]);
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
