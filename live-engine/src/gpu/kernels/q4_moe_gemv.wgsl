// The routed experts' matrices times their inputs, for k < count:
// y[k R + r] = W_e[r] . x_k with e = route[ro + k], where W stacks every
// expert's [R, n] bf16 matrix and x_k starts at vec4 k xs (xs = 0: all read
// one input). P: R, n, count, ro, xs. Workgroups (ceil(R / 8), count).

const WG: u32 = 256u;
const LANES: u32 = 32u;

@group(0) @binding(0) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> route: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

var<workgroup> part: array<f32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let R = p(0u);
    let n4 = p(1u) / 4u;
    let k = wid.y;
    let lane = tid % LANES;
    let r = wid.x * (WG / LANES) + tid / LANES;
    let e = route[p(3u) + k];
    let xo = k * p(4u);
    var acc = vec4<f32>(0.0);
    if (r < R) {
        let base = (e * R + r) * n4;
        for (var j = lane; j < n4; j += LANES) {
            acc += bf4(W[base + j]) * x[xo + j];
        }
    }
    part[tid] = acc.x + acc.y + acc.z + acc.w;
    workgroupBarrier();
    for (var s = LANES / 2u; s > 0u; s = s / 2u) {
        if (lane < s) {
            part[tid] += part[tid + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u && r < R) {
        y[k * R + r] = part[tid];
    }
}
