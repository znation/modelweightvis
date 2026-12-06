// q4_moe_gemv for e4m3 experts: W packs four bytes per word, and element
// (r, j) of expert e is scaled by sc[(e R / br + r / br) nb + j / bc] (block
// scales, nb = ceil(n / bc) per block row). P: R, n, count, ro, xs, br, bc, nb.

const WG: u32 = 256u;
const LANES: u32 = 32u;

@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> route: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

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
    let br = p(5u);
    let bc4 = p(6u) / 4u;
    var acc = 0.0;
    if (r < R) {
        let base = (e * R + r) * n4;
        let srow = ((e * R + r) / br) * p(7u);
        for (var j = lane; j < n4; j += LANES) {
            acc += dot(e4m3x4(W[base + j]), x[xo + j]) * sc[srow + j / bc4];
        }
    }
    part[tid] = acc;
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
