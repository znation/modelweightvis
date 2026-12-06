// The indexer's top-k of the C group scores (all >= +0, so their bits order
// as u32s): sel[g] = 1 for the k highest, ties going to the lower index, 0
// otherwise. P: C, k. One workgroup.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> sc: array<u32>;
@group(0) @binding(1) var<storage, read_write> sel: array<u32>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let C = p(0u);
    let k = p(1u);
    // The k-th largest score, bit by bit from the top.
    var t = 0u;
    for (var b = 31; b >= 0; b--) {
        let cand = t | (1u << u32(b));
        var n = 0.0;
        for (var g = tid; g < C; g += WG) {
            n += select(0.0, 1.0, sc[g] >= cand);
        }
        if (u32(wg_sum(n, tid)) >= k) {
            t = cand;
        }
    }
    var above = 0.0;
    for (var g = tid; g < C; g += WG) {
        let s = sc[g];
        sel[g] = select(0u, 1u, s > t);
        above += select(0.0, 1.0, s > t);
    }
    let need = k - u32(wg_sum(above, tid));
    storageBarrier();
    if (tid == 0u) {
        var taken = 0u;
        for (var g = 0u; g < C; g++) {
            if (sc[g] == t && taken < need) {
                sel[g] = 1u;
                taken++;
            }
        }
    }
}
