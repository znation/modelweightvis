// Backward of q4_qsa_qk per head (query heads [0, nh), then key heads): undo
// the rotation of the incoming gradient (gq, or gk for the current token's
// key), then the RMS norm (weights (1 + w)) against the projection, into the
// query rows (2 h hd ..) or key rows (2 nh hd + g hd ..) of the stacked delta.
// P: nh, nkv, hd, rot, pos, eps.

const WG: u32 = 64u;

@group(0) @binding(0) var<storage, read> gq: array<f32>;
@group(0) @binding(1) var<storage, read> gk: array<f32>;
@group(0) @binding(2) var<storage, read> proj: array<f32>;
@group(0) @binding(3) var<storage, read> nw: array<f32>;
@group(0) @binding(4) var<storage, read> cs: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst: array<f32>;

var<workgroup> gy: array<f32, 256>;

fn gin(isq: bool, o: u32) -> f32 {
    if (isq) {
        return gq[o];
    }
    return gk[o];
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let nh = p(0u);
    let hd = p(2u);
    let rot = p(3u);
    let half = rot / 2u;
    let row = wid.x;
    let isq = row < nh;
    let g = row - nh;
    let go = select(g * hd, row * hd, isq);
    let xo = select(2u * nh * hd + g * hd, row * 2u * hd, isq);
    let wo = select(hd, 0u, isq);
    let t = p(4u) * rot;
    // Undo the rotation: the transpose, i.e. the same rotation by -θ.
    for (var i = tid; i < hd; i += WG) {
        var v = gin(isq, go + i);
        if (i < half) {
            v = gin(isq, go + i) * cs[t + i] + gin(isq, go + i + half) * cs[t + half + i];
        } else if (i < rot) {
            let j = i - half;
            v = gin(isq, go + i) * cs[t + j] - gin(isq, go + j) * cs[t + half + j];
        }
        gy[i] = v;
    }
    workgroupBarrier();
    var ss = 0.0;
    var dt = 0.0;
    for (var i = tid; i < hd; i += WG) {
        let x = proj[xo + i];
        ss += x * x;
        dt += nw[wo + i] * gy[i] * x;
    }
    ss = wg_sum(ss, tid);
    dt = wg_sum(dt, tid);
    let r = inverseSqrt(ss / f32(hd) + pf(5u));
    let c3 = r * r * r / f32(hd) * dt;
    for (var i = tid; i < hd; i += WG) {
        dst[xo + i] = r * nw[wo + i] * gy[i] - c3 * proj[xo + i];
    }
}
