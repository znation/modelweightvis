// y[off + r] = W[r] . x (+ b[r] if flags & 1) (+ res[r] if flags & 2), for
// r < rows. W may stack several matrices that read the same x (q, k and v).
// P: rows, n (columns), flags, off, xoff (x starts at vec4 xoff). 32 lanes
// per row, eight rows per workgroup; workgroups may span a 2-D grid.

const WG: u32 = 256u;
const LANES: u32 = 32u;

@group(0) @binding(0) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> res: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> part: array<f32, WG>;

@compute @workgroup_size(WG)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let rows = p(0u);
    let n4 = p(1u) / 4u;
    let flags = p(2u);
    let xo = p(4u);
    let lane = tid % LANES;
    let r = (wid.x + wid.y * nw.x) * (WG / LANES) + tid / LANES;
    var acc = vec4<f32>(0.0);
    if (r < rows) {
        let base = r * n4;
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
    if (lane == 0u && r < rows) {
        var v = part[tid];
        if ((flags & 1u) != 0u) {
            v += b[r];
        }
        if ((flags & 2u) != 0u) {
            v += res[r];
        }
        y[p(3u) + r] = v;
    }
}
