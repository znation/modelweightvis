// Backward of the q and k L2 norms per key head kh (one workgroup each),
// summing the gq̃, gk̃ of its value heads (gdn, from q4_dn_bwd_core):
// with n = 1 / sqrt(|x|² + 1e-6) and gy the incoming gradient, gx = n gy -
// n³ x <x, gy> (times 1 / sqrt(kd) for q). Writes gc's q and k channels.
// Also the gates of its value heads: dst[bo + h] = gβ β (1 - β) and
// dst[ao + h] = -gα α exp(A_log) σ(a + dt_bias).
// P: Hk, Hv, kd, bo, ao (gate rows in dst), pbo, pao (b, a in proj).

const WG: u32 = 128u;

@group(0) @binding(0) var<storage, read> gdn: array<f32>;
@group(0) @binding(1) var<storage, read> c: array<f32>;
@group(0) @binding(2) var<storage, read> act: array<f32>;
@group(0) @binding(3) var<storage, read> proj: array<f32>;
@group(0) @binding(4) var<storage, read> par: array<f32>;
@group(0) @binding(5) var<storage, read_write> gc: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let Hk = p(0u);
    let Hv = p(1u);
    let kd = p(2u);
    let rep = Hv / Hk;
    let kh = wid.x;
    let qo = kh * kd;
    let ko = Hk * kd + kh * kd;
    var a = vec4<f32>(0.0);
    for (var i = tid; i < kd; i += WG) {
        var gq = 0.0;
        var gk = 0.0;
        for (var t = 0u; t < rep; t++) {
            let h = kh * rep + t;
            gq += gdn[2u * h * kd + i];
            gk += gdn[(2u * h + 1u) * kd + i];
        }
        let q = c[qo + i];
        let k = c[ko + i];
        a += vec4<f32>(q * q, k * k, q * gq, k * gk);
    }
    let qq = wg_sum(a.x, tid);
    let kk = wg_sum(a.y, tid);
    let qg = wg_sum(a.z, tid);
    let kg = wg_sum(a.w, tid);
    let nq = inverseSqrt(qq + 1e-6);
    let nk = inverseSqrt(kk + 1e-6);
    let sc = inverseSqrt(f32(kd));
    for (var i = tid; i < kd; i += WG) {
        var gq = 0.0;
        var gk = 0.0;
        for (var t = 0u; t < rep; t++) {
            let h = kh * rep + t;
            gq += gdn[2u * h * kd + i];
            gk += gdn[(2u * h + 1u) * kd + i];
        }
        gc[qo + i] = sc * (nq * gq - nq * nq * nq * c[qo + i] * qg);
        gc[ko + i] = nk * gk - nk * nk * nk * c[ko + i] * kg;
    }
    if (tid < rep) {
        let h = kh * rep + tid;
        let ab = 2u * Hk * kd;
        let beta = act[ab + 2u * h];
        let alpha = act[ab + 2u * h + 1u];
        let gb = gdn[2u * Hv * kd + 2u * h];
        let ga = gdn[2u * Hv * kd + 2u * h + 1u];
        dst[p(3u) + h] = gb * beta * (1.0 - beta);
        let x = proj[p(6u) + h] + par[Hv + h];
        dst[p(4u) + h] = -ga * alpha * exp(par[h]) * sigmoid(x);
    }
}
