// Compress index group gr once its ratio tokens are in: the mean of their
// raw keys, RMS-normed (weights (1 + w) at nw[wo, wo + idim)) and rotated at
// the group's first position, into kc[gr]. P: idim, ratio, gr, eps, wo, rot.
// One workgroup.

const WG: u32 = 64u;

@group(0) @binding(0) var<storage, read> kraw: array<f32>;
@group(0) @binding(1) var<storage, read> nw: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read_write> kc: array<f32>;

var<workgroup> y: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let d = p(0u);
    let ratio = p(1u);
    let gr = p(2u);
    let rot = p(5u);
    let half = rot / 2u;
    let first = gr * ratio;
    var ss = 0.0;
    for (var i = tid; i < d; i += WG) {
        var m = 0.0;
        for (var s = 0u; s < ratio; s++) {
            m += kraw[(first + s) * d + i];
        }
        m /= f32(ratio);
        y[i] = m;
        ss += m * m;
    }
    let r = inverseSqrt(wg_sum(ss, tid) / f32(d) + pf(3u));
    for (var i = tid; i < d; i += WG) {
        y[i] *= r * nw[p(4u) + i];
    }
    workgroupBarrier();
    let t = first * rot;
    for (var i = tid; i < d; i += WG) {
        var v = y[i];
        if (i < half) {
            v = y[i] * cs[t + i] - y[i + half] * cs[t + half + i];
        } else if (i < rot) {
            let j = i - half;
            v = y[i] * cs[t + j] + y[j] * cs[t + half + j];
        }
        kc[gr * d + i] = v;
    }
}
