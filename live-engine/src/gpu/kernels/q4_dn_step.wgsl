// One step of the gated delta rule for value head h (one workgroup each),
// from the convolved q | k | v in c and the gate inputs a, b in proj:
//   q̃ = q / |q| / sqrt(kd), k̃ = k / |k| (key head h / rep, eps 1e-6 inside),
//   β = sigmoid(b_h), α = exp(-exp(A_log_h) softplus(a_h + dt_bias_h)),
//   S' = α S + k̃ δᵀ with δ = β (v - α Sᵀk̃), o = S'ᵀq̃ = α Sᵀq̃ + δ (k̃ . q̃).
// S is [kd, vd] per head (row-major); this step reads Sin and writes Sout.
// Saved in act for the backward: [q̃ | k̃] per key head (2 Hk kd), then
// [β, α] per value head (2 Hv), o (Hv vd), then [Sᵀq̃ | Sᵀk̃] of the old S
// (2 Hv vd). par = [A_log (Hv) | dt_bias (Hv)].
// P: Hk, Hv, kd, vd, boff, aoff (b and a in proj).

const WG: u32 = 128u;

@group(0) @binding(0) var<storage, read> c: array<f32>;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read> par: array<f32>;
@group(0) @binding(3) var<storage, read> Sin: array<f32>;
@group(0) @binding(4) var<storage, read_write> Sout: array<f32>;
@group(0) @binding(5) var<storage, read_write> act: array<f32>;

var<workgroup> qn: array<f32, 256>;
var<workgroup> kn: array<f32, 256>;
var<workgroup> red2: array<vec2<f32>, WG>;

fn sum2(v: vec2<f32>, tid: u32) -> vec2<f32> {
    red2[tid] = v;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s = s / 2u) {
        if (tid < s) {
            red2[tid] += red2[tid + s];
        }
        workgroupBarrier();
    }
    let r = red2[0];
    workgroupBarrier();
    return r;
}

fn softplus(x: f32) -> f32 {
    return select(log(1.0 + exp(x)), x, x > 20.0);
}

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
    let vo = 2u * Hk * kd + h * vd;
    var ss = vec2<f32>(0.0);
    for (var i = tid; i < kd; i += WG) {
        let q = c[qo + i];
        let k = c[ko + i];
        qn[i] = q;
        kn[i] = k;
        ss += vec2<f32>(q * q, k * k);
    }
    ss = sum2(ss, tid);
    let rq = inverseSqrt(ss.x + 1e-6) * inverseSqrt(f32(kd));
    let rk = inverseSqrt(ss.y + 1e-6);
    var dot_qk = 0.0;
    for (var i = tid; i < kd; i += WG) {
        qn[i] *= rq;
        kn[i] *= rk;
        dot_qk += qn[i] * kn[i];
    }
    let gamma = sum2(vec2<f32>(dot_qk, 0.0), tid).x;
    let beta = sigmoid(proj[p(4u) + h]);
    let alpha = exp(-exp(par[h]) * softplus(proj[p(5u) + h] + par[Hv + h]));
    // act offsets.
    let ab = 2u * Hk * kd;
    let oo = ab + 2u * Hv;
    let sq = oo + Hv * vd;
    if (h % (Hv / Hk) == 0u) {
        for (var i = tid; i < kd; i += WG) {
            act[qo + i] = qn[i];
            act[ko + i] = kn[i];
        }
    }
    if (tid == 0u) {
        act[ab + 2u * h] = beta;
        act[ab + 2u * h + 1u] = alpha;
    }
    let base = h * kd * vd;
    for (var j = tid; j < vd; j += WG) {
        var sk = 0.0;
        var sqv = 0.0;
        for (var i = 0u; i < kd; i++) {
            let s = Sin[base + i * vd + j];
            sk += s * kn[i];
            sqv += s * qn[i];
        }
        let delta = beta * (c[vo + j] - alpha * sk);
        for (var i = 0u; i < kd; i++) {
            let at = base + i * vd + j;
            Sout[at] = alpha * Sin[at] + kn[i] * delta;
        }
        act[oo + h * vd + j] = alpha * sqv + delta * gamma;
        act[sq + h * vd + j] = sqv;
        act[sq + Hv * vd + h * vd + j] = sk;
    }
}
