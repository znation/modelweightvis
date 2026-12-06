// Backward of the delta rule for value head h (one workgroup each), with the
// old state S constant, from go (o's gradient) and the saved act (see
// q4_dn_step). With u = v - α Sᵀk̃ and γ = k̃ . q̃:
//   gv = β γ go                          -> gc[2 Hk kd + h vd + j]
//   gβ = γ <go, u>,  gα = <go, Sᵀq̃> - β γ <go, Sᵀk̃>
//   gq̃ = α S go + β <go, u> k̃,  gk̃ = β <go, u> q̃ - α β γ S go
// gq̃, gk̃ go to gdn[(2 h) kd ..] and gdn[(2 h + 1) kd ..]; gβ, gα to
// gdn[2 Hv kd + 2 h ..]. P: Hk, Hv, kd, vd.

const WG: u32 = 128u;

@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> act: array<f32>;
@group(0) @binding(2) var<storage, read> c: array<f32>;
@group(0) @binding(3) var<storage, read> S: array<f32>;
@group(0) @binding(4) var<storage, read_write> gc: array<f32>;
@group(0) @binding(5) var<storage, read_write> gdn: array<f32>;

var<workgroup> gov: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let Hk = p(0u);
    let Hv = p(1u);
    let kd = p(2u);
    let vd = p(3u);
    let h = wid.x;
    let kh = h / (Hv / Hk);
    let qo = kh * kd;
    let ko = Hk * kd + kh * kd;
    let ab = 2u * Hk * kd;
    let sq = ab + 2u * Hv + Hv * vd;
    let sk = sq + Hv * vd;
    let vo = 2u * Hk * kd + h * vd;
    let beta = act[ab + 2u * h];
    let alpha = act[ab + 2u * h + 1u];
    var gm = 0.0;
    for (var i = tid; i < kd; i += WG) {
        gm += act[qo + i] * act[ko + i];
    }
    let gamma = wg_sum(gm, tid);
    var a_gu = 0.0;
    var a_sq = 0.0;
    var a_sk = 0.0;
    for (var j = tid; j < vd; j += WG) {
        let g = go[h * vd + j];
        gov[j] = g;
        let skj = act[sk + h * vd + j];
        a_gu += g * (c[vo + j] - alpha * skj);
        a_sq += g * act[sq + h * vd + j];
        a_sk += g * skj;
        gc[vo + j] = beta * gamma * g;
    }
    let gu = wg_sum(a_gu, tid);
    let gsq = wg_sum(a_sq, tid);
    let gsk = wg_sum(a_sk, tid);
    let base = h * kd * vd;
    for (var i = tid; i < kd; i += WG) {
        var sg = 0.0;
        for (var j = 0u; j < vd; j++) {
            sg += S[base + i * vd + j] * gov[j];
        }
        gdn[2u * h * kd + i] = alpha * sg + beta * gu * act[ko + i];
        gdn[(2u * h + 1u) * kd + i] = beta * gu * act[qo + i] - alpha * beta * gamma * sg;
    }
    if (tid == 0u) {
        gdn[2u * Hv * kd + 2u * h] = gamma * gu;
        gdn[2u * Hv * kd + 2u * h + 1u] = gsq - beta * gamma * gsk;
    }
}
