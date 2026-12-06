// DeltaNet's gated norm per value head h (one workgroup each):
// r = w ⊙ o / sqrt(mean(o²) + eps) · sigmoid(Z_h), with o at act[oo + h vd]
// and Z at proj[zo + h vd]; w (plain, vd) is shared by the heads.
// P: vd, eps, oo, zo.

const WG: u32 = 128u;

@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> r: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let vd = p(0u);
    let h = wid.x;
    let o = p(2u) + h * vd;
    let z = p(3u) + h * vd;
    var ss = 0.0;
    for (var j = tid; j < vd; j += WG) {
        ss += act[o + j] * act[o + j];
    }
    let rs = inverseSqrt(wg_sum(ss, tid) / f32(vd) + pf(1u));
    for (var j = tid; j < vd; j += WG) {
        r[h * vd + j] = w[j] * act[o + j] * rs * sigmoid(proj[z + j]);
    }
}
