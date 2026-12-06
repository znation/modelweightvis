// QSA's query and key heads after the projections (proj = [q_proj | k | v]
// outputs, where q_proj interleaves per head a query (hd) and a gate (hd)):
// workgroups [0, nh) norm and rotate query heads into qrot; workgroups
// [nh, nh + nkv) norm and rotate key heads into K at row pos and copy the
// value head into V. Norms are RMS with weights (1 + w) given in nw = [q_norm
// (hd) | k_norm (hd) | ...]; RoPE rotates the first rot dims (pairs i, i +
// rot / 2) by cs row pos = [cos | sin] (rot / 2 each).
// P: nh, nkv, hd, rot, pos, eps.

const WG: u32 = 64u;

@group(0) @binding(0) var<storage, read> proj: array<f32>;
@group(0) @binding(1) var<storage, read> nw: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read_write> qrot: array<f32>;
@group(0) @binding(4) var<storage, read_write> K: array<f32>;
@group(0) @binding(5) var<storage, read_write> V: array<f32>;

var<workgroup> y: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let nh = p(0u);
    let nkv = p(1u);
    let hd = p(2u);
    let rot = p(3u);
    let pos = p(4u);
    let half = rot / 2u;
    let row = wid.x;
    let isq = row < nh;
    let g = row - nh;
    let kvd = nkv * hd;
    let xo = select(2u * nh * hd + g * hd, row * 2u * hd, isq);
    let wo = select(hd, 0u, isq);
    var ss = 0.0;
    for (var i = tid; i < hd; i += WG) {
        ss += proj[xo + i] * proj[xo + i];
    }
    let r = inverseSqrt(wg_sum(ss, tid) / f32(hd) + pf(5u));
    for (var i = tid; i < hd; i += WG) {
        y[i] = proj[xo + i] * r * nw[wo + i];
    }
    workgroupBarrier();
    let t = pos * rot;
    for (var i = tid; i < hd; i += WG) {
        var v = y[i];
        if (i < half) {
            v = y[i] * cs[t + i] - y[i + half] * cs[t + half + i];
        } else if (i < rot) {
            let j = i - half;
            v = y[i] * cs[t + j] + y[j] * cs[t + half + j];
        }
        if (isq) {
            qrot[row * hd + i] = v;
        } else {
            K[pos * kvd + g * hd + i] = v;
            V[pos * kvd + g * hd + i] = proj[2u * nh * hd + kvd + g * hd + i];
        }
    }
}
