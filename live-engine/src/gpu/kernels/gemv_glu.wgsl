// The MLP's first half over W = [gate; up] (stacked by rows): gu = [gate x;
// up x] and act = silu(gate x) * (up x). P: inter, n (columns). 32 lanes per
// row of both matrices, eight rows per workgroup.

const WG: u32 = 256u;
const LANES: u32 = 32u;

@group(0) @binding(0) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> gu: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;

var<workgroup> pg: array<f32, WG>;
var<workgroup> pu: array<f32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let inter = p(0u);
    let n4 = p(1u) / 4u;
    let lane = tid % LANES;
    let r = wid.x * (WG / LANES) + tid / LANES;
    var ag = vec4<f32>(0.0);
    var au = vec4<f32>(0.0);
    if (r < inter) {
        let bg = r * n4;
        let bu = (inter + r) * n4;
        for (var j = lane; j < n4; j += LANES) {
            let xv = x[j];
            ag += bf4(W[bg + j]) * xv;
            au += bf4(W[bu + j]) * xv;
        }
    }
    pg[tid] = ag.x + ag.y + ag.z + ag.w;
    pu[tid] = au.x + au.y + au.z + au.w;
    workgroupBarrier();
    for (var s = LANES / 2u; s > 0u; s = s / 2u) {
        if (lane < s) {
            pg[tid] += pg[tid + s];
            pu[tid] += pu[tid + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u && r < inter) {
        let g = pg[tid];
        let u = pu[tid];
        gu[r] = g;
        gu[inter + r] = u;
        act[r] = g / (1.0 + exp(-g)) * u;
    }
}
