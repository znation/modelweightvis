//! The checkpoint's layout as the live decoder reads it: which linear layers
//! each transformer layer has, and which safetensors files hold them.

use anyhow::Context;

use crate::config::LiveConfig;

/// Taps per transformer layer: q, k, v, o, gate, up, down.
pub const TAPS_PER_LAYER: usize = 7;

/// One layer's linear layers in tap order: (module path, out, in, has bias).
pub fn tap_shapes(cfg: &LiveConfig) -> [(&'static str, usize, usize, bool); TAPS_PER_LAYER] {
    let (h, b, m) = (cfg.hidden, cfg.attention_bias, cfg.mlp_bias);
    let (q_dim, kv_dim) = (cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
    [
        ("self_attn.q_proj", q_dim, h, b),
        ("self_attn.k_proj", kv_dim, h, b),
        ("self_attn.v_proj", kv_dim, h, b),
        ("self_attn.o_proj", h, q_dim, cfg.o_bias),
        ("mlp.gate_proj", cfg.intermediate, h, m),
        ("mlp.up_proj", cfg.intermediate, h, m),
        ("mlp.down_proj", h, cfg.intermediate, m),
    ]
}

/// The shard file names a `model.safetensors.index.json` names, sorted and
/// deduplicated. A checkpoint without an index is the single `model.safetensors`.
pub fn shard_names(index_json: &[u8]) -> anyhow::Result<Vec<String>> {
    let v: serde_json::Value = serde_json::from_slice(index_json)?;
    let map = v["weight_map"]
        .as_object()
        .context("index has no weight_map")?;
    let mut files: Vec<String> = map
        .values()
        .filter_map(|f| f.as_str())
        .map(str::to_string)
        .collect();
    files.sort();
    files.dedup();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_are_listed_once_in_order() {
        let index = br#"{"metadata":{},"weight_map":{"a":"m-2.safetensors",
            "b":"m-1.safetensors","c":"m-2.safetensors"}}"#;
        assert_eq!(
            shard_names(index).unwrap(),
            vec!["m-1.safetensors", "m-2.safetensors"]
        );
        assert!(shard_names(b"{}").is_err());
    }
}
