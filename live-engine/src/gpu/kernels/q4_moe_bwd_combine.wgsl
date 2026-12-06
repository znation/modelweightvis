// Backward of q4_moe_combine and the router, from gy (the block output's
// gradient): gyk[k D + d] = w_k gy[d] (each expert's output gradient),
// gsh[d] = σ(seg) gy[d] (the shared expert's), and the stacked front delta:
// dfront[e] = 0 for e < E except the routed experts', w_k (gw_k - sum_j w_j
// gw_j) with gw_k = gy . yk_k, and dfront[so] = σ'(seg) gy . sh.
// P: D, count, E, ro, so. One workgroup.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> gy: array<f32>;
@group(0) @binding(1) var<storage, read> yk: array<f32>;
@group(0) @binding(2) var<storage, read> route: array<u32>;
@group(0) @binding(3) var<storage, read> front: array<f32>;
@group(0) @binding(4) var<storage, read> sh: array<f32>;
@group(0) @binding(5) var<storage, read_write> gyk: array<f32>;
@group(0) @binding(6) var<storage, read_write> gsh: array<f32>;
@group(0) @binding(7) var<storage, read_write> dfront: array<f32>;

var<workgroup> gw: array<f32, 16>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let D = p(0u);
    let K = p(1u);
    let E = p(2u);
    let ro = p(3u);
    let seg = front[p(4u)];
    let sg = sigmoid(seg);
    var ash = 0.0;
    for (var d = tid; d < D; d += WG) {
        let g = gy[d];
        gsh[d] = sg * g;
        ash += g * sh[d];
        for (var k = 0u; k < K; k++) {
            gyk[k * D + d] = bitcast<f32>(route[ro + 16u + k]) * g;
        }
    }
    let gseg = wg_sum(ash, tid) * sg * (1.0 - sg);
    for (var k = 0u; k < K; k++) {
        var a = 0.0;
        for (var d = tid; d < D; d += WG) {
            a += gy[d] * yk[k * D + d];
        }
        let s = wg_sum(a, tid);
        if (tid == 0u) {
            gw[k] = s;
        }
    }
    for (var e = tid; e < E; e += WG) {
        dfront[e] = 0.0;
    }
    workgroupBarrier();
    storageBarrier();
    if (tid == 0u) {
        var mean = 0.0;
        for (var k = 0u; k < K; k++) {
            mean += bitcast<f32>(route[ro + 16u + k]) * gw[k];
        }
        for (var k = 0u; k < K; k++) {
            let w = bitcast<f32>(route[ro + 16u + k]);
            dfront[route[ro + k]] = w * (gw[k] - mean);
        }
        dfront[p(4u)] = gseg;
    }
}
