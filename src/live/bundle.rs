//! `--live MODEL --live-out DIR` / `--live-space SPACE`: a live view with no
//! server. The rendered viewer gets a `live-<hash>/` directory holding the engine as
//! WebAssembly (`live-engine/web/pkg`, built by `live-engine/build-web.sh`),
//! the in-page session (`live-engine/web/live.js`), the overlay, and
//! `meta.json`: the session metadata the server would serve (bin grid and
//! calibration baseline, measured here), plus where the page streams the
//! weights from, a Hub repo at a pinned revision. The hash is of the
//! directory's contents: the Space app serves assets as immutable, so a new
//! bundle must come at new URLs (index.html itself is not cached that way).

use std::ffi::OsString;
use std::path::Path;

use anyhow::{bail, Context};
use clap::Parser;
use serde_json::{json, Value};
use tokio::runtime::Runtime;

use super::server::OVERLAY_JS;
use super::session::{prepare, LiveOpts, Prepared};
use super::viewer;
use crate::ModelArgs;

/// Everything `live-<hash>/` holds besides `meta.json`.
const ASSETS: [(&str, &[u8]); 4] = [
    ("live.js", include_bytes!("../../live-engine/web/live.js")),
    ("overlay.js", OVERLAY_JS.as_bytes()),
    (
        "pkg/live_engine.js",
        include_bytes!("../../live-engine/web/pkg/live_engine.js"),
    ),
    (
        "pkg/live_engine_bg.wasm",
        include_bytes!("../../live-engine/web/pkg/live_engine_bg.wasm"),
    ),
];

/// Marks the script tag that loads the session, so a rewrite replaces it.
const SESSION_ATTR: &str = "data-live-session";

/// `live-<hash>`: named for its contents (FNV-1a over `meta.json` and the assets).
fn live_dir_name(meta: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let parts = std::iter::once(meta.as_bytes()).chain(ASSETS.iter().map(|(_, b)| *b));
    for part in parts {
        for &b in part.iter().chain(&[0u8]) {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    format!("live-{h:016x}")
}

pub fn run(opts: &LiveOpts, rt: &Runtime) -> anyhow::Result<()> {
    anyhow::ensure!(
        !super::engine::is_qwen4(&opts.model),
        "Qwen4 is too large to run in a browser; serve it with --live instead of --live-out / --live-space"
    );
    let (repo, revision) = hub_origin(&opts.model)?;
    let Some(out) = &opts.out else {
        // Deploying only: stage the bundle in the temp dir.
        let out = std::env::temp_dir().join(format!("modelweightvis-live-{}", std::process::id()));
        let done = run(
            &LiveOpts {
                out: Some(out.clone()),
                ..opts.clone()
            },
            rt,
        );
        let _ = std::fs::remove_dir_all(&out);
        return done;
    };
    eprintln!("[live] rendering the viewer into {}", out.display());
    viewer::render(&opts.model, &opts.name, out, opts.three_d, rt)?;
    anyhow::ensure!(
        viewer::is_viewer(out),
        "the render left no viewer in {}",
        out.display()
    );
    // The page is for others: name the checkpoint by its Hub origin, not by
    // this machine's cache path.
    let origin = format!("hf://{repo}@{revision}");
    for path in [opts.model.clone(), opts.model.canonicalize()?] {
        scrub(out, &path.to_string_lossy(), &origin)?;
    }
    let status = |state: &str, detail: String| eprintln!("[live] {state}: {detail}");
    let Prepared { mut meta, .. } = prepare(opts, out, &status)?;
    let files = shard_files(&opts.model)?;
    let sizes = files
        .iter()
        .map(|f| Ok(std::fs::metadata(opts.model.join(f))?.len()))
        .collect::<anyhow::Result<Vec<u64>>>()?;
    let extra = json!({
        "model": repo,
        "repo": repo,
        "revision": revision,
        "files": files,
        "sizes": sizes,
        "max_tokens": opts.max_tokens,
        // f32 → JSON as written (0.7, not 0.699999988).
        "temp": format!("{}", opts.temp).parse::<f64>().unwrap_or(0.0),
    });
    for (k, v) in extra.as_object().into_iter().flatten() {
        meta[k] = v.clone();
    }
    write(out, &meta)?;
    eprintln!("[live] wrote the browser live view to {}", out.display());
    if let Some(space) = &opts.space {
        deploy(out, space, rt)?;
    }
    Ok(())
}

/// Add `live-<hash>/` to the rendered viewer in `out` (replacing any older
/// one) and load it from index.html.
fn write(out: &Path, meta: &Value) -> anyhow::Result<()> {
    let meta = meta.to_string();
    let name = live_dir_name(&meta);
    for e in std::fs::read_dir(out)?.flatten() {
        let old = e.file_name().to_string_lossy().into_owned();
        if old.starts_with("live-") && old != name && e.path().is_dir() {
            std::fs::remove_dir_all(e.path())?;
        }
    }
    let live = out.join(&name);
    std::fs::create_dir_all(live.join("pkg"))?;
    std::fs::write(live.join("meta.json"), &meta)?;
    for (file, bytes) in ASSETS {
        std::fs::write(live.join(file), bytes).with_context(|| format!("writing {name}/{file}"))?;
    }
    let index = out.join("index.html");
    let html: String = std::fs::read_to_string(&index)?
        .lines()
        .filter(|l| !l.contains(SESSION_ATTR))
        .flat_map(|l| [l, "\n"])
        .collect();
    let tag = format!(r#"<script type="module" {SESSION_ATTR} src="{name}/live.js"></script>"#);
    let html = match html.rfind("</body>") {
        Some(i) => format!("{}{tag}\n{}", &html[..i], &html[i..]),
        None => format!("{html}{tag}\n"),
    };
    std::fs::write(&index, html)?;
    Ok(())
}

/// Replace `from` with `to` in the viewer's index.html and labels.json (2D)
/// or meta.json (3D).
fn scrub(out: &Path, from: &str, to: &str) -> anyhow::Result<()> {
    for name in ["index.html", "labels.json", "meta.json"] {
        let path = out.join(name);
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if text.contains(from) {
            std::fs::write(&path, text.replace(from, to))?;
        }
    }
    Ok(())
}

/// `modelweightvis --out OUT --space SPACE --3d`, in process: with no inputs,
/// arbvis deploys the rendered directory as it is, and the `--3d` deploy
/// syncs every file in it (the 2D one only `tiles/` and `labels.json`).
fn deploy(out: &Path, space: &str, rt: &Runtime) -> anyhow::Result<()> {
    let argv: [OsString; 6] = [
        "modelweightvis".into(),
        "--out".into(),
        out.into(),
        "--space".into(),
        space.into(),
        "--3d".into(),
    ];
    let args = ModelArgs::try_parse_from(argv)?;
    rt.block_on(arbvis::run(
        args.into_arbvis_args(),
        arbvis::Registry::with_defaults(),
    ))
    .with_context(|| format!("deploying to the Space {space}"))?;
    eprintln!("[live] deployed: https://huggingface.co/spaces/{space}");
    Ok(())
}

/// `(org/name, commit)` of a checkpoint in the Hugging Face cache
/// (`…/models--org--name/snapshots/<commit>`), which the page fetches from.
fn hub_origin(model: &Path) -> anyhow::Result<(String, String)> {
    fn name(p: Option<&Path>) -> Option<&str> {
        p.and_then(Path::file_name).and_then(|n| n.to_str())
    }
    let dir = model.canonicalize().unwrap_or_else(|_| model.to_path_buf());
    let snapshots = dir.parent();
    let origin = match (
        name(Some(&dir)),
        name(snapshots),
        name(snapshots.and_then(Path::parent)),
    ) {
        (Some(rev), Some("snapshots"), Some(repo)) => repo
            .strip_prefix("models--")
            .and_then(|r| r.split_once("--"))
            .map(|(org, name)| (format!("{org}/{name}"), rev.to_string())),
        _ => None,
    };
    match origin {
        Some(o) => Ok(o),
        None => bail!(
            "a browser live view streams the weights from the Hugging Face Hub, so --live \
             needs a model from the Hugging Face cache (`org/name`), not {}",
            model.display()
        ),
    }
}

/// The checkpoint's safetensors files, in the order the page feeds them.
fn shard_files(model: &Path) -> anyhow::Result<Vec<String>> {
    let index = model.join("model.safetensors.index.json");
    if index.exists() {
        live_engine::shapes::shard_names(&std::fs::read(&index)?)
    } else {
        Ok(vec!["model.safetensors".to_string()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hub_origin_comes_from_the_cache_layout() {
        let root = tempfile::tempdir().unwrap();
        let snap = root
            .path()
            .join("models--Qwen--Qwen3-0.6B/snapshots/abc123");
        std::fs::create_dir_all(&snap).unwrap();
        assert_eq!(
            hub_origin(&snap).unwrap(),
            ("Qwen/Qwen3-0.6B".to_string(), "abc123".to_string())
        );
        let err = hub_origin(root.path()).unwrap_err().to_string();
        assert!(err.contains("Hugging Face cache"), "{err}");
    }

    #[test]
    fn write_replaces_the_session_with_one_named_for_its_contents() {
        let out = tempfile::tempdir().unwrap();
        let index = out.path().join("index.html");
        std::fs::write(&index, "<html><body><p>map</p></body></html>\n").unwrap();
        let old = json!({"repo": "a/b", "tensors": [], "baseline": "x"});
        let meta = json!({"repo": "a/b", "tensors": []});
        write(out.path(), &old).unwrap();
        write(out.path(), &meta).unwrap();
        write(out.path(), &meta).unwrap();
        let name = live_dir_name(&meta.to_string());
        assert_ne!(name, live_dir_name(&old.to_string()));
        let html = std::fs::read_to_string(&index).unwrap();
        assert_eq!(html.matches(SESSION_ATTR).count(), 1, "{html}");
        assert!(html.contains(&format!(r#"src="{name}/live.js""#)), "{html}");
        assert!(html.ends_with("</script>\n</body></html>\n"), "{html}");
        let dirs: Vec<String> = std::fs::read_dir(out.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("live-"))
            .collect();
        assert_eq!(dirs, [name.as_str()], "the older bundle is removed");
        let live = out.path().join(&name);
        let got: Value =
            serde_json::from_slice(&std::fs::read(live.join("meta.json")).unwrap()).unwrap();
        assert_eq!(got, meta);
        for (file, bytes) in ASSETS {
            assert_eq!(std::fs::read(live.join(file)).unwrap(), bytes, "{file}");
        }
        let wasm = std::fs::read(live.join("pkg/live_engine_bg.wasm")).unwrap();
        assert_eq!(&wasm[..4], b"\0asm");
    }

    #[test]
    fn scrub_replaces_the_local_path_in_the_viewer() {
        let out = tempfile::tempdir().unwrap();
        let p = out.path();
        std::fs::write(p.join("index.html"), "<span>/home/me/snap</span>").unwrap();
        std::fs::write(p.join("labels.json"), r#"{"inputs":["/home/me/snap"]}"#).unwrap();
        scrub(p, "/home/me/snap", "hf://a/b@c").unwrap();
        let read = |n: &str| std::fs::read_to_string(p.join(n)).unwrap();
        assert_eq!(read("index.html"), "<span>hf://a/b@c</span>");
        assert_eq!(read("labels.json"), r#"{"inputs":["hf://a/b@c"]}"#);
    }
}
