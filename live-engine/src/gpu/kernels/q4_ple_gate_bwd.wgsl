// Backward of q4_ple_gate from gG: per stream i, with g_i = σ(ŝ_i),
// gŝ_i = g_i (1 - g_i) gG_i . V, gs_i = gŝ_i / (2 sqrt|s_i|) (0 within the
// clamp), then gkn_i = gs_i qn_i / sqrt(D) and gqn_i = gs_i kn_i / sqrt(D);
// V's rows of the stacked delta get dkv[hc D + d] = sum_i g_i gG[i D + d].
// P: D, hc. One workgroup.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read> gG: array<f32>;
@group(0) @binding(1) var<storage, read> ps: array<f32>;
@group(0) @binding(2) var<storage, read> kn: array<f32>;
@group(0) @binding(3) var<storage, read> qn: array<f32>;
@group(0) @binding(4) var<storage, read> kv: array<f32>;
@group(0) @binding(5) var<storage, read_write> gkn: array<f32>;
@group(0) @binding(6) var<storage, read_write> gqn: array<f32>;
@group(0) @binding(7) var<storage, read_write> dkv: array<f32>;

var<workgroup> gate: array<f32, 16>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) tid: u32) {
    let D = p(0u);
    let hc = p(1u);
    let vo = hc * D;
    let rd = inverseSqrt(f32(D));
    for (var i = 0u; i < hc; i++) {
        let s = ps[i];
        let gt = sigmoid(sign(s) * sqrt(max(abs(s), 1e-6)));
        var a = 0.0;
        for (var d = tid; d < D; d += WG) {
            a += gG[i * D + d] * kv[vo + d];
        }
        let gsh = wg_sum(a, tid) * gt * (1.0 - gt);
        let gs = select(0.0, gsh / (2.0 * sqrt(abs(s))), abs(s) > 1e-6);
        for (var d = tid; d < D; d += WG) {
            gkn[i * D + d] = gs * qn[i * D + d] * rd;
            gqn[i * D + d] = gs * kn[i * D + d] * rd;
        }
        if (tid == 0u) {
            gate[i] = gt;
        }
    }
    workgroupBarrier();
    for (var d = tid; d < D; d += WG) {
        var acc = 0.0;
        for (var i = 0u; i < hc; i++) {
            acc += gate[i] * gG[i * D + d];
        }
        dkv[vo + d] = acc;
    }
}
