//! The viewer `--live` lights up when no `--live-viewer` is given: rendered
//! from the checkpoint into the system temp dir on first use, and reused while
//! the checkpoint's files and this binary are unchanged.

use std::collections::hash_map::DefaultHasher;
use std::ffi::OsString;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::Context;
use clap::Parser;
use tokio::runtime::Runtime;

use crate::ModelArgs;

/// The viewer for `model`, at `$TMPDIR/modelweightvis-live/<checkpoint>/<render>`:
/// one directory per checkpoint path and viewer (2D, or 3D with `three_d`),
/// holding the one render that matches the checkpoint's files (and this
/// binary) now. Renders it when there is none.
pub fn cached(model: &Path, title: &str, three_d: bool, rt: &Runtime) -> anyhow::Result<PathBuf> {
    let model = model
        .canonicalize()
        .with_context(|| model.display().to_string())?;
    let root = std::env::temp_dir()
        .join("modelweightvis-live")
        .join(if three_d {
            hex(&(&model, "3d"))
        } else {
            hex(&model)
        });
    let dir = root.join(hex(&render_key(&model)?));
    if is_viewer(&dir) {
        eprintln!("[live] reusing the viewer in {}", dir.display());
        return Ok(dir);
    }
    // Older renders of this checkpoint (and renders cut short) are replaced,
    // not kept beside the new one: a render of a small model is ~1 GB.
    if let Ok(entries) = std::fs::read_dir(&root) {
        for e in entries.flatten() {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
    std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
    let tmp = root.join(format!(".partial-{}", std::process::id()));
    eprintln!(
        "[live] rendering the viewer into {} (once per checkpoint)",
        dir.display()
    );
    let rendered = render(&model, title, &tmp, three_d, rt).and_then(|()| {
        anyhow::ensure!(
            is_viewer(&tmp),
            "the render left no viewer in {}",
            tmp.display()
        );
        std::fs::rename(&tmp, &dir).with_context(|| format!("moving it to {}", dir.display()))
    });
    if let Err(e) = rendered {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e.context("rendering the viewer (or pass one with --live-viewer)"));
    }
    Ok(dir)
}

/// `modelweightvis MODEL --out OUT --title TITLE [--3d]`, in process.
pub(super) fn render(
    model: &Path,
    title: &str,
    out: &Path,
    three_d: bool,
    rt: &Runtime,
) -> anyhow::Result<()> {
    let mut argv: Vec<OsString> = vec![
        "modelweightvis".into(),
        model.into(),
        "--out".into(),
        out.into(),
        "--title".into(),
        title.into(),
        "--live-text-only".into(),
    ];
    if three_d {
        argv.push("--3d".into());
    }
    let args = ModelArgs::try_parse_from(argv)?;
    let mut registry = arbvis::Registry::with_defaults();
    crate::register_all(&mut registry, &args);
    rt.block_on(arbvis::run(args.into_arbvis_args(), registry))
}

/// A rendered viewer: index.html plus labels.json (2D) or meta.json (3D).
pub(super) fn is_viewer(dir: &Path) -> bool {
    dir.join("index.html").is_file()
        && (dir.join("labels.json").is_file() || dir.join("meta.json").is_file())
}

/// Changes when any file of the checkpoint, or this binary, does.
fn render_key(model: &Path) -> anyhow::Result<impl Hash> {
    let stamp = |p: &Path| {
        std::fs::metadata(p)
            .map(|m| (m.len(), m.modified().unwrap_or(SystemTime::UNIX_EPOCH)))
            .ok()
    };
    let mut files: Vec<(OsString, Option<(u64, SystemTime)>)> = std::fs::read_dir(model)
        .with_context(|| format!("reading {}", model.display()))?
        .flatten()
        .map(|e| (e.file_name(), stamp(&e.path())))
        .collect();
    files.sort();
    let exe = std::env::current_exe().ok().and_then(|p| stamp(&p));
    Ok((files, exe))
}

fn hex(v: &impl Hash) -> String {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    format!("{:016x}", h.finish())
}
