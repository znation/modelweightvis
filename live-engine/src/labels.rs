//! Where each tensor is drawn in a rendered viewer: the live bins are sized
//! from these rectangles. A 2D viewer lists them in `labels.json` (canvas
//! pixels); a 3D (`--3d`) viewer in its `meta.json` manifest (voxel boxes,
//! each tensor's face extruded through its layer's depth), which the overlay
//! lights through a glow plane of at most [`GLOW_MAX`] texels a side.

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

/// Most glow texels along a side of the 3D overlay's planes (kept in step
/// with `glowScale` in `src/live/overlay.js`).
pub const GLOW_MAX: f64 = 256.0;

/// Glow texels per manifest voxel for a volume of `vol_dim` voxels.
pub fn glow_scale(vol_dim: [f64; 3]) -> f64 {
    (GLOW_MAX / vol_dim[0].max(vol_dim[1]).max(1.0)).min(1.0)
}

/// Tensor name → (width, height) of its box face in glow texels, from the
/// bytes of a 3D viewer's `meta.json`; empty when they do not parse.
pub fn volume_faces(meta_json: &[u8]) -> HashMap<String, (f64, f64)> {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(meta_json) else {
        return HashMap::new();
    };
    let dims = |key: &serde_json::Value| -> Option<[f64; 3]> {
        let a = key.as_array()?;
        Some([
            a.first()?.as_f64()?,
            a.get(1)?.as_f64()?,
            a.get(2)?.as_f64()?,
        ])
    };
    // The manifest is in the detail grid's voxels (`bricks.vol_dim`), or the
    // grid's own when there is no separate detail grid.
    let Some(vol) = dims(&v["bricks"]["vol_dim"]).or_else(|| dims(&v["grid_extent"])) else {
        return HashMap::new();
    };
    let s = glow_scale(vol);
    v["manifest"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|e| {
            let b = &e["bbox"];
            let side = |lo: &str, hi: &str| Some((b[hi].as_f64()? - b[lo].as_f64()?) * s);
            let (w, h) = (side("x0", "x1")?, side("y0", "y1")?);
            Some((e["name"].as_str()?.to_string(), (w.max(1.0), h.max(1.0))))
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

    #[test]
    fn volume_faces_scale_the_manifest_boxes_to_the_glow_planes() {
        let meta = br#"{"grid_extent":[256,256,116],"bricks":{"vol_dim":[1024,1024,464]},
            "manifest":[{"name":"q","bbox":{"x0":0,"y0":0,"z0":16,"x1":73,"y1":1024,"z1":32}},
                        {"name":"n","bbox":{"x0":8,"y0":511,"z0":16,"x1":155,"y1":512,"z1":32}}]}"#;
        let f = volume_faces(meta);
        assert_eq!(f["q"], (73.0 / 4.0, 256.0));
        assert_eq!(f["n"], (147.0 / 4.0, 1.0), "at least one texel a side");
        let small = br#"{"grid_extent":[64,32,8],"manifest":[{"name":"a","bbox":{"x0":0,"y0":0,"z0":0,"x1":64,"y1":32,"z1":8}}]}"#;
        assert_eq!(
            volume_faces(small)["a"],
            (64.0, 32.0),
            "never finer than the voxels"
        );
        assert!(volume_faces(b"[]").is_empty());
    }
}
