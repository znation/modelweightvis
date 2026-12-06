// The indexer's queries and raw key after index_qk_proj (iproj = [q (ih
// heads of idim) | k (idim)]): workgroups [0, ih) norm (weights (1 + w) at
// nw[wo, wo + idim)) and rotate query heads into iq; workgroup ih copies the
// raw key (neither normed nor rotated) into kraw at row pos.
// P: ih, idim, rot, pos, eps, wo.

const WG: u32 = 64u;

@group(0) @binding(0) var<storage, read> iproj: array<f32>;
@group(0) @binding(1) var<storage, read> nw: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read_write> iq: array<f32>;
@group(0) @binding(4) var<storage, read_write> kraw: array<f32>;

var<workgroup> y: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let ih = p(0u);
    let d = p(1u);
    let rot = p(2u);
    let pos = p(3u);
    let half = rot / 2u;
    let h = wid.x;
    if (h == ih) {
        for (var i = tid; i < d; i += WG) {
            kraw[pos * d + i] = iproj[ih * d + i];
        }
        return;
    }
    var ss = 0.0;
    for (var i = tid; i < d; i += WG) {
        ss += iproj[h * d + i] * iproj[h * d + i];
    }
    let r = inverseSqrt(wg_sum(ss, tid) / f32(d) + pf(4u));
    for (var i = tid; i < d; i += WG) {
        y[i] = iproj[h * d + i] * r * nw[p(5u) + i];
    }
    workgroupBarrier();
    let t = pos * rot;
    for (var i = tid; i < d; i += WG) {
        var v = y[i];
        if (i < half) {
            v = y[i] * cs[t + i] - y[i + half] * cs[t + half + i];
        } else if (i < rot) {
            let j = i - half;
            v = y[i] * cs[t + j] + y[j] * cs[t + half + j];
        }
        iq[h * d + i] = v;
    }
}
