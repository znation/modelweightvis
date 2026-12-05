// From the fused q|k|v projection outputs, one workgroup per head: query heads
// [0, nh) and key heads [nh, nh + nkv) are optionally RMS-normed (norm, with
// weights qw / kw) and rotated by rotate-half RoPE at position pos (table
// row: cos, then sin); queries go to qrot, keys into the key cache at pos.
// Heads [nh + nkv, nh + 2 nkv) copy the values into the value cache.
// P: nh, nkv, d, pos, eps, norm, qd (= nh d), kvd (= nkv d).

const WG: u32 = 64u;

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> qw: array<f32>;
@group(0) @binding(2) var<storage, read> kw: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<f32>;
@group(0) @binding(4) var<storage, read_write> qrot: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<f32>;
@group(0) @binding(6) var<storage, read_write> vc: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let nh = p(0u);
    let nkv = p(1u);
    let d = p(2u);
    let pos = p(3u);
    let norm = p(5u) != 0u;
    let qd = p(6u);
    let kvd = p(7u);
    let h2 = d / 2u;
    let row = wid.x;
    if (row >= nh + nkv) {
        let g = row - nh - nkv;
        for (var i = tid; i < d; i += WG) {
            vc[pos * kvd + g * d + i] = qkv[qd + kvd + g * d + i];
        }
        return;
    }
    let isq = row < nh;
    let src = select(qd + (row - nh) * d, row * d, isq);
    let dst = select(pos * kvd + (row - nh) * d, row * d, isq);
    let t = pos * d;
    var r = 1.0;
    if (norm) {
        var ss = 0.0;
        for (var i = tid; i < d; i += WG) {
            let v = qkv[src + i];
            ss += v * v;
        }
        r = inverseSqrt(wg_sum(ss, tid) / f32(d) + pf(4u));
    }
    for (var i = tid; i < h2; i += WG) {
        var a = qkv[src + i] * r;
        var b = qkv[src + i + h2] * r;
        if (norm) {
            a *= select(kw[i], qw[i], isq);
            b *= select(kw[i + h2], qw[i + h2], isq);
        }
        let c = cs[t + i];
        let s = cs[t + h2 + i];
        let ya = a * c - b * s;
        let yb = a * s + b * c;
        if (isq) {
            qrot[dst + i] = ya;
            qrot[dst + i + h2] = yb;
        } else {
            kc[dst + i] = ya;
            kc[dst + i + h2] = yb;
        }
    }
}
