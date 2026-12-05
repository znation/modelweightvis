// In-place softmax over each head's first T scores (rows stride apart).
// P: T, stride. One workgroup per head.

const WG: u32 = 256u;

@group(0) @binding(0) var<storage, read_write> s: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let T = p(0u);
    let o = wid.x * p(1u);
    var m = -3.402823e38;
    for (var t = tid; t < T; t += WG) {
        m = max(m, s[o + t]);
    }
    m = wg_max(m, tid);
    var sum = 0.0;
    for (var t = tid; t < T; t += WG) {
        let e = exp(s[o + t] - m);
        s[o + t] = e;
        sum += e;
    }
    sum = wg_sum(sum, tid);
    for (var t = tid; t < T; t += WG) {
        s[o + t] = s[o + t] / sum;
    }
}
