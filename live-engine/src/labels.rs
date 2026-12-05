//! Where each tensor is drawn in a rendered viewer, from its `labels.json`:
//! the live bins are sized from these rectangles.

use std::collections::HashMap;

/// Tensor name → (width, height) in canvas pixels, from the bytes of a
/// viewer's `labels.json` (a list of files, `{files: [...]}`, or
/// `{scenes: [{files: [...]}]}`); empty when they do not parse.
pub fn bboxes(labels_json: &[u8]) -> HashMap<String, (f64, f64)> {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(labels_json) else {
        return HashMap::new();
    };
    let mut files: Vec<&serde_json::Value> = Vec::new();
    match &v {
        serde_json::Value::Array(a) => files.extend(a),
        serde_json::Value::Object(o) => {
            if let Some(a) = o.get("files").and_then(|f| f.as_array()) {
                files.extend(a);
            }
            for scene in o
                .get("scenes")
                .and_then(|s| s.as_array())
                .into_iter()
                .flatten()
            {
                files.extend(
                    scene
                        .get("files")
                        .and_then(|f| f.as_array())
                        .into_iter()
                        .flatten(),
                );
            }
        }
        _ => {}
    }
    files
        .into_iter()
        .filter_map(|f| {
            let name = f.get("name")?.as_str()?;
            let b: Vec<f64> = f
                .get("bbox")?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_f64())
                .collect();
            (b.len() == 4).then(|| {
                (
                    name.to_string(),
                    ((b[2] - b[0]).max(1.0), (b[3] - b[1]).max(1.0)),
                )
            })
        })
        .collect()
}

/// A tensor's rectangle; a tied `lm_head.weight` is drawn on the embedding's.
pub fn bbox_for(bboxes: &HashMap<String, (f64, f64)>, name: &str) -> Option<(f64, f64)> {
    bboxes.get(name).copied().or_else(|| {
        (name == "lm_head.weight")
            .then(|| {
                bboxes
                    .iter()
                    .find(|(k, _)| k.ends_with("embed_tokens.weight"))
                    .map(|(_, v)| *v)
            })
            .flatten()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bboxes_from_every_labels_shape_and_lm_head_fallback() {
        let b = bboxes(
            br#"[{"name":"a","bbox":[0,0,10,20]},{"name":"model.embed_tokens.weight","bbox":[5,5,105,55]}]"#,
        );
        assert_eq!(b["a"], (10.0, 20.0));
        assert_eq!(bbox_for(&b, "lm_head.weight"), Some((100.0, 50.0)));
        let b = bboxes(
            br#"{"scenes":[{"files":[{"name":"x","bbox":[0,0,4,4]}]}],"files":[{"name":"y","bbox":[1,1,2,9]}]}"#,
        );
        assert_eq!((b["x"], b["y"]), ((4.0, 4.0), (1.0, 8.0)));
        assert_eq!(bbox_for(&b, "missing"), None);
        assert!(bboxes(b"not json").is_empty());
    }
}
