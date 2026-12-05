// Backward of qk_rope per head (query heads [0, nh), key heads after): undo
// the rotation of the incoming gradient (gq / gk, with respect to the rotated
// vectors), then, with the norm, apply the RMS-norm backward against the
// pre-norm projections in qkv. Writes the gradients with respect to the q and
// k projections into gqkv[0, qd + kvd). P: nh, nkv, d, pos, eps, norm, qd.

const WG: u32 = 64u;

@group(0) @binding(0) var<storage, read> gq: array<f32>;
@group(0) @binding(1) var<storage, read> gk: array<f32>;
@group(0) @binding(2) var<storage, read> qkv: array<f32>;
@group(0) @binding(3) var<storage, read> qw: array<f32>;
@group(0) @binding(4) var<storage, read> kw: array<f32>;
@group(0) @binding(5) var<storage, read> cs: array<f32>;
@group(0) @binding(6) var<storage, read_write> gqkv: array<f32>;

// A branch, not select(): both arms of select() are read, and o can be past
// the end of the shorter key gradient.
fn gin(isq: bool, o: u32) -> f32 {
    if (isq) {
        return gq[o];
    }
    return gk[o];
}

fn wt(isq: bool, i: u32) -> f32 {
    return select(kw[i], qw[i], isq);
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let nh = p(0u);
    let d = p(2u);
    let norm = p(5u) != 0u;
    let qd = p(6u);
    let h2 = d / 2u;
    let row = wid.x;
    let isq = row < nh;
    let go = select((row - nh) * d, row * d, isq);
    let xo = select(qd + (row - nh) * d, row * d, isq);
    let t = p(3u) * d;
    var r = 1.0;
    var c3 = 0.0;
    if (norm) {
        var ss = 0.0;
        var dt = 0.0;
        for (var i = tid; i < h2; i += WG) {
            let c = cs[t + i];
            let s = cs[t + h2 + i];
            let ga = gin(isq, go + i) * c + gin(isq, go + i + h2) * s;
            let gb = gin(isq, go + i + h2) * c - gin(isq, go + i) * s;
            let xa = qkv[xo + i];
            let xb = qkv[xo + i + h2];
            ss += xa * xa + xb * xb;
            dt += wt(isq, i) * ga * xa + wt(isq, i + h2) * gb * xb;
        }
        ss = wg_sum(ss, tid);
        dt = wg_sum(dt, tid);
        r = inverseSqrt(ss / f32(d) + pf(4u));
        c3 = r * r * r / f32(d) * dt;
    }
    for (var i = tid; i < h2; i += WG) {
        let c = cs[t + i];
        let s = cs[t + h2 + i];
        var ga = gin(isq, go + i) * c + gin(isq, go + i + h2) * s;
        var gb = gin(isq, go + i + h2) * c - gin(isq, go + i) * s;
        if (norm) {
            ga = r * wt(isq, i) * ga - c3 * qkv[xo + i];
            gb = r * wt(isq, i + h2) * gb - c3 * qkv[xo + i + h2];
        }
        gqkv[xo + i] = ga;
        gqkv[xo + i + h2] = gb;
    }
}
