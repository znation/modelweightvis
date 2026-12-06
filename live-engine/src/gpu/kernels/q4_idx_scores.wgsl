// The indexer's score of each complete group g < C:
// sc[g] = scale sum_h relu(iq_h . kc_g). P: C, ih, idim, scale. Threads: C.

@group(0) @binding(0) var<storage, read> iq: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> sc: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= p(0u)) {
        return;
    }
    let d4 = p(2u) / 4u;
    var acc = 0.0;
    for (var h = 0u; h < p(1u); h++) {
        var dp = 0.0;
        for (var i = 0u; i < d4; i++) {
            dp += dot(iq[h * d4 + i], kc[g * d4 + i]);
        }
        acc += select(0.0, dp, dp > 0.0);
    }
    sc[g] = acc * pf(3u);
}
