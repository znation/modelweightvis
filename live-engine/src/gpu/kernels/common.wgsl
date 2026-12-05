// Prepended to every kernel. Conventions: matrices are row-major bf16, packed
// two to a u32 (element 2k in the low half), as on disk; everything else is
// f32. Scalar arguments arrive in `P` (floats bit-cast), one 256-byte slot per
// dispatch in a shared uniform buffer.

struct Params {
    v: array<vec4<u32>, 5>,
}

@group(1) @binding(0) var<uniform> P: Params;

fn p(i: u32) -> u32 {
    return P.v[i / 4u][i % 4u];
}

fn pf(i: u32) -> f32 {
    return bitcast<f32>(p(i));
}

fn bf_lo(w: u32) -> f32 {
    return bitcast<f32>(w << 16u);
}

fn bf_hi(w: u32) -> f32 {
    return bitcast<f32>(w & 0xffff0000u);
}

// Four consecutive bf16 values.
fn bf4(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y));
}

// Element `i` of a packed bf16 array, given the word that holds it.
fn bf_at(w: u32, i: u32) -> f32 {
    return select(bf_lo(w), bf_hi(w), (i & 1u) == 1u);
}
