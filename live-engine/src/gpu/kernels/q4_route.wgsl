// The router: softmax over the E logits lg[lo, lo + E), the top k (ties to
// the lower index) renormalised to sum to one. Writes route[ro + i] = the
// i-th expert and route[ro + 16 + i] = its weight (f32 bits), i < k.
// P: E, k, lo, ro. One workgroup.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> lg: array<f32>;
@group(0) @binding(1) var<storage, read_write> route: array<u32>;

var<workgroup> bv: array<f32, WG>;
var<workgroup> bi: array<u32, WG>;
var<workgroup> taken: array<u32, 1024>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let E = p(0u);
    let K = p(1u);
    let lo = p(2u);
    let ro = p(3u);
    for (var e = tid; e < E; e += WG) {
        taken[e] = 0u;
    }
    workgroupBarrier();
    var total = 0.0;
    var top = -3.402823e38;
    for (var i = 0u; i < K; i++) {
        var v = -3.402823e38;
        var at = 0xffffffffu;
        for (var e = tid; e < E; e += WG) {
            let l = lg[lo + e];
            if (taken[e] == 0u && (l > v || at == 0xffffffffu)) {
                v = l;
                at = e;
            }
        }
        bv[tid] = v;
        bi[tid] = at;
        workgroupBarrier();
        for (var s = WG / 2u; s > 0u; s = s / 2u) {
            if (tid < s) {
                let ov = bv[tid + s];
                let oi = bi[tid + s];
                if (oi != 0xffffffffu && (bi[tid] == 0xffffffffu || ov > bv[tid] || (ov == bv[tid] && oi < bi[tid]))) {
                    bv[tid] = ov;
                    bi[tid] = oi;
                }
            }
            workgroupBarrier();
        }
        let best = bi[0];
        let val = bv[0];
        workgroupBarrier();
        if (i == 0u) {
            top = val;
        }
        // Weights relative to the largest logit, normalised below.
        let w = exp(val - top);
        total += w;
        if (tid == 0u) {
            taken[best] = 1u;
            route[ro + i] = best;
            route[ro + 16u + i] = bitcast<u32>(w);
        }
        workgroupBarrier();
    }
    storageBarrier();
    if (tid < K) {
        route[ro + 16u + tid] = bitcast<u32>(bitcast<f32>(route[ro + 16u + tid]) / total);
    }
}
