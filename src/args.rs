//! Tensor-aware CLI surface that flattens [`arbvis::Args`] and adds the
//! model-side flags (`--moe`, the `--probe` family, `--summary-stat`,
//! `--cka-sample`, `--finetune` / `--no-finetune`, `--diff-metric`,
//! `--layout`).
//!
//! The diff / layout flags used to live on `arbvis::Args` directly, which meant
//! `arbvis --help` advertised them even though they only do anything when
//! a tensor-aware backend is registered (and the byte-only `arbvis`
//! binary errors out at runtime if the user actually passes them). After
//! the split they're owned here, so `arbvis --help` advertises only the
//! flags it can actually run, and `modelweightvis --help` advertises
//! both halves.
//!
//! Clap's `#[command(flatten)]` makes the two structs share a single
//! `Command`, so `--diff` (defined on `arbvis::Args`) and `--finetune`
//! (defined here) can reference each other in `requires =` / `conflicts_with`
//! constraints just as if they lived on the same struct. The cross-crate
//! visibility doesn't matter to clap — `arbvis::Args` derives `Parser` /
//! `FromArgMatches`, which is all the flatten machinery needs.

use std::path::PathBuf;

use arbvis::LayoutMode;
use clap::{Parser, ValueEnum};

use crate::format::{DiffMetric, SummaryStat};
use crate::live::{resolve_model_dir, Calibration, LiveOpts};
use crate::probe::{ProbeOpts, ProbeSource};

/// Everything that picks what to render or where: `--live` renders nothing.
const LIVE_REFUSES: [&str; 7] = [
    "moe",
    "diff",
    "files",
    "file_list",
    "out",
    "space",
    "regen_html",
];

/// CLI mirror of [`crate::format::DiffMetric`]. Kept separate from the core type so
/// the clap derive's variant-doc strings and enum-discoverable help text
/// don't leak into the library API.
#[derive(Clone, Copy, Debug, ValueEnum, Default)]
pub enum DiffMetricArg {
    /// Per-tensor RMS-normalized signed delta. Stable across tensors of
    /// different scale; default.
    #[default]
    Rms,
    /// Absolute delta on a log brightness scale. Honest about raw magnitudes.
    AbsLog,
    /// Ternary: identical bytes → black; any change → full saturation.
    Exact,
}

impl From<DiffMetricArg> for DiffMetric {
    fn from(a: DiffMetricArg) -> Self {
        match a {
            DiffMetricArg::Rms => DiffMetric::Rms,
            DiffMetricArg::AbsLog => DiffMetric::AbsLog,
            DiffMetricArg::Exact => DiffMetric::Exact,
        }
    }
}

/// CLI mirror of [`crate::format::SummaryStat`]. Kept separate from the core type
/// for the same reason as [`DiffMetricArg`] — the clap derive's
/// variant-doc strings shouldn't leak into the library API.
#[derive(Clone, Copy, Debug, ValueEnum, Default)]
pub enum SummaryStatArg {
    /// √(mean(x²)). Default — comparable across tensors of different scale.
    #[default]
    Rms,
    /// √(sum(x²)). Honest about total magnitude; varies with tensor size.
    Frobenius,
    /// mean(|x|). Stable, dominated by typical-magnitude entries.
    MeanAbs,
    /// Fraction of |x| < 1e-6. Surfaces dead / near-dead experts.
    Sparsity,
}

impl From<SummaryStatArg> for SummaryStat {
    fn from(a: SummaryStatArg) -> Self {
        match a {
            SummaryStatArg::Rms => SummaryStat::Rms,
            SummaryStatArg::Frobenius => SummaryStat::Frobenius,
            SummaryStatArg::MeanAbs => SummaryStat::MeanAbs,
            SummaryStatArg::Sparsity => SummaryStat::Sparsity,
        }
    }
}

/// CLI mirror of [`crate::data::MoeNorm`] — how each `--moe` summary panel's
/// per-cell scalars are scaled into the heatmap range. Kept separate from the
/// core enum so the clap derive's variant-doc help text stays out of the
/// library API (same rationale as [`SummaryStatArg`]).
#[derive(Clone, Copy, Debug, ValueEnum, Default)]
pub enum MoeNormArg {
    /// Linear `0 → panel-max`. Keeps a zero anchor; crushes contrast when
    /// values cluster near the max. The original behaviour.
    Max,
    /// Linear `panel-min → panel-max`. Stretches the actual range to reveal
    /// per-expert spread; drops the zero anchor.
    MinMax,
    /// Robust min-max: clip to the 2nd/98th percentiles, then stretch. Reveals
    /// the bulk spread while ignoring a lone outlier expert. Default.
    #[default]
    Percentile,
}

impl From<MoeNormArg> for crate::data::MoeNorm {
    fn from(a: MoeNormArg) -> Self {
        match a {
            MoeNormArg::Max => crate::data::MoeNorm::Max,
            MoeNormArg::MinMax => crate::data::MoeNorm::MinMax,
            MoeNormArg::Percentile => crate::data::MoeNorm::Percentile,
        }
    }
}

/// CLI choice for layout strategy. Mirrors [`arbvis::LayoutMode`].
#[derive(Clone, Copy, Debug, ValueEnum, Default)]
pub enum LayoutArg {
    /// Force architectural (structure-aware) layout, and make a failed parse
    /// fatal: a model file that matched a format plugin but couldn't be parsed
    /// has no tensor metadata, so the layout can't build — instead of silently
    /// falling back to byte-Hilbert, the run aborts. Default. Use `hilbert` to
    /// force the byte view.
    #[default]
    Arch,
    /// Force the legacy global-Hilbert layout (1 px = 1 byte). Useful for
    /// non-tensor inputs and regression-checking the old output.
    Hilbert,
}

impl From<LayoutArg> for LayoutMode {
    fn from(a: LayoutArg) -> Self {
        match a {
            // arbvis treats the forced layout id opaquely; "arch" names this
            // crate's `ArchLayoutPlugin`.
            LayoutArg::Arch => LayoutMode::Forced("arch"),
            LayoutArg::Hilbert => LayoutMode::Hilbert,
        }
    }
}

/// Tensor-aware visualization built on `arbvis`.
///
/// Flattens [`arbvis::Args`] (the byte-only CLI surface) and adds the
/// tensor-aware flags. [`crate::register_all`] reads the model-side fields to
/// build the source providers / set the registry layout mode;
/// [`ModelArgs::into_arbvis_args`] yields the inner `arbvis::Args` for the call
/// into `arbvis::run`.
///
/// Named `ModelArgs` rather than `Args` because clap's `#[command(flatten)]`
/// creates an implicit `ArgGroup` keyed on the inner struct's type name.
/// Two structs both named `Args` on the same `Command` collide on that
/// group name and trip a debug-build assertion in clap.
#[derive(Parser)]
#[command(author, version, about, long_about = None)]
// The `--live-*` flags need `--live`, and are refused with what `--live` is
// refused with. A plain `requires = "live"` is not enough: clap excuses a
// missing requirement when it conflicts with an argument that is present, so
// `--live-cpu some/file` would pass and silently drop the flag.
#[command(group(
    clap::ArgGroup::new("live_flags")
        .multiple(true)
        .requires("live")
        .conflicts_with_all(LIVE_REFUSES)
))]
// `--probe*` only make sense alongside the MoE viewer, expressed as a
// `requires = "moe"` on each probe flag.
pub struct ModelArgs {
    #[command(flatten)]
    pub arbvis: arbvis::Args,

    /// Visualize a single MoE model as a tabbed, multi-scene render. MODEL is
    /// a local path or hf:// URL. Two scenes are produced from one load and the
    /// viewer switches between them:
    ///
    /// • **Summary** — per-expert scalar heatmaps, one panel per weight
    ///   (gate_proj / up_proj / down_proj / router) as a layers × experts grid
    ///   (one cell per expert; scalar chosen by `--summary-stat`). Surfaces
    ///   outlier experts, layer-wise magnitude trends, and dead experts.
    ///
    /// • **CKA** — per-(layer, weight) expert-vs-expert linear-CKA similarity
    ///   matrices (`n_experts × n_experts`, diagonal 1.0); off-diagonal blocks
    ///   reveal redundant expert clusters. Uses Gaussian random projection on
    ///   the input axis (see `--cka-sample`).
    ///
    /// `--probe` adds a behavioral panel to each scene. Renders the 2D tabbed
    /// viewer (`--out` / `--space`); incompatible with `--3d`, whose volume
    /// bundle has no tab switcher.
    #[arg(
        long,
        value_name = "MODEL",
        conflicts_with_all = ["diff", "files", "file_list", "finetune", "no_finetune", "show_xet_xorbs"]
    )]
    pub moe: Option<PathBuf>,

    /// Force-treat the second --diff argument as a finetune of the first.
    /// In finetune mode, tensors present only on the base side are rendered
    /// as crosshatched grey (informational); anything present only on the
    /// finetune side (or with a mismatched shape) is treated as a contract
    /// violation and aborts the run. Without --finetune / --no-finetune the
    /// relation is auto-detected from the HF model card (`base_model` +
    /// `base_model_relation`) when both args are `hf://` model URLs, and
    /// defaults to non-finetune otherwise.
    #[arg(long, requires = "diff", conflicts_with = "no_finetune")]
    pub finetune: bool,

    /// Force-treat the diff as NOT a finetune (overrides auto-detection).
    /// In this mode, tensors/files present only on one side render as red
    /// (original-only) or green (modified-only) crosshatch.
    #[arg(long = "no-finetune", requires = "diff", conflicts_with = "finetune")]
    pub no_finetune: bool,

    /// How per-element tensor deltas are encoded for visualization
    /// (applies to `--diff`).
    #[arg(long, value_enum, default_value_t = DiffMetricArg::Rms)]
    pub diff_metric: DiffMetricArg,

    /// Which per-expert scalar the `--moe` summary scene computes from each
    /// FFN weight. `rms` (default) is comparable across tensors of different
    /// scale; `frobenius` is honest about total magnitude; `mean-abs` is
    /// stable and dominated by typical entries; `sparsity` surfaces dead
    /// experts.
    #[arg(long, value_enum, default_value_t = SummaryStatArg::Rms)]
    pub summary_stat: SummaryStatArg,

    /// How each `--moe` summary panel's per-cell scalars are scaled into the
    /// heatmap colour range (panels are normalised independently).
    /// `percentile` (default) is a robust min-max that clips the 2nd/98th
    /// percentiles first so one dominant or dead expert doesn't compress
    /// everyone else; `min-max` stretches `panel-min → panel-max` to reveal
    /// per-expert spread; `max` maps `0 → panel-max`, keeping a zero anchor
    /// but crushing contrast when experts cluster near the max.
    #[arg(long, value_enum, default_value_t = MoeNormArg::Percentile)]
    pub moe_norm: MoeNormArg,

    /// Random-projection dimension for the `--moe` CKA scene. Trades CKA estimation
    /// accuracy for compute: smaller is faster (per-pair cost is O(k² · d_out)),
    /// larger preserves CKA more accurately (the projection becomes lossless
    /// as k approaches d_in). Default 128 lands the full 24-layer × 3-weight
    /// Qwen MoE compute under a minute on a laptop and produces visually
    /// stable heatmaps. Range: 16..=4096.
    #[arg(long, value_name = "K", default_value_t = 128, value_parser = clap::value_parser!(u32).range(16..=4096))]
    pub cka_sample: u32,

    /// Run a routing-faithful forward pass on a probe input and add a
    /// behavioral panel to each `--moe` scene: a per-`(layer, expert)`
    /// routing-frequency heatmap in the summary scene, and per-layer
    /// `n_experts × n_experts` routing co-activation matrices in the CKA
    /// scene. Without `--probe-text` / `--probe-file` / `--probe-url`, uses a
    /// small bundled default snippet of varied prose / code / dialogue.
    /// Requires `--moe`. Supported architectures: `Qwen2MoeForCausalLM`,
    /// `MixtralForCausalLM`.
    #[arg(long, requires = "moe")]
    pub probe: bool,

    /// Override the bundled probe with literal text. Mutually exclusive with
    /// `--probe-file` and `--probe-url`. Implies `--probe`.
    #[arg(long, value_name = "TEXT", requires = "moe", conflicts_with_all = ["probe_file", "probe_url"])]
    pub probe_text: Option<String>,

    /// Override the bundled probe with the contents of a local UTF-8 text
    /// file. Mutually exclusive with `--probe-text` and `--probe-url`.
    /// Implies `--probe`.
    #[arg(long, value_name = "PATH", requires = "moe", conflicts_with_all = ["probe_text", "probe_url"])]
    pub probe_file: Option<PathBuf>,

    /// Override the bundled probe with text fetched from a URL. Accepts
    /// plain HTTPS URLs (returns the response body as UTF-8 text) or
    /// `hf://...` URLs (downloads via the HF Hub). Mutually exclusive with
    /// `--probe-text` and `--probe-file`. Implies `--probe`.
    #[arg(long, value_name = "URL", requires = "moe", conflicts_with_all = ["probe_text", "probe_file"])]
    pub probe_url: Option<String>,

    /// Layout strategy for arranging tensors on the canvas.
    ///
    /// `arch` (default): force structure-aware layout, and abort if it can't be
    /// built. Each tensor is rendered at its natural 2D element shape (1 px = 1
    /// element); transformer blocks stack vertically with corresponding
    /// sub-tensors pixel-aligned across the stack. A model file that matched a
    /// format plugin but failed to parse has no tensor metadata, so the run
    /// aborts rather than silently degrading to a byte view — modelweightvis is
    /// for tensor files (use arbvis directly for arbitrary binaries). Applies to
    /// the 2D render, the `--3d` volume, and `--diff`; `--moe` renders its own
    /// scene layouts.
    ///
    /// `hilbert`: force the legacy layout. 1 px = 1 byte along a global
    /// Hilbert curve over the concatenated source bytes. Reproduces the
    /// pre-architectural output for regression checks.
    #[arg(long, value_enum, default_value_t = LayoutArg::Arch)]
    pub layout: LayoutArg,

    /// Light up a rendered viewer live. Runs MODEL (a dense Llama / Qwen2 /
    /// Qwen3 checkpoint: a local directory, or `org/name` / `hf://org/name`
    /// already in the local Hugging Face cache) token by token, and streams how
    /// much each block of weights mattered for each chosen token to a rendered
    /// viewer, served at http://127.0.0.1:PORT/ (and opened in the browser)
    /// until interrupted. Uses the Apple-silicon GPU when there is one.
    /// Render a viewer for `--live-viewer`: leave out the tensors the live
    /// view never runs (multi-token-prediction heads, vision towers), as the
    /// viewers `--live` renders itself do.
    #[arg(long, help_heading = "Live view")]
    pub live_text_only: bool,

    #[arg(
        long,
        value_name = "MODEL",
        conflicts_with_all = LIVE_REFUSES,
        help_heading = "Live view"
    )]
    pub live: Option<String>,

    /// Viewer directory rendered with `modelweightvis <MODEL> --out DIR` from
    /// the same (unquantized) checkpoint. Default: render one into the system
    /// temp dir on first use, and reuse it while the checkpoint is unchanged.
    #[arg(
        long,
        value_name = "DIR",
        group = "live_flags",
        help_heading = "Live view"
    )]
    pub live_viewer: Option<PathBuf>,

    /// Port for the live server (bound to 127.0.0.1).
    #[arg(
        long,
        default_value_t = 8765,
        group = "live_flags",
        help_heading = "Live view"
    )]
    pub live_port: u16,

    /// Canvas pixels per display bin: smaller is a finer grid and bigger frames.
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..), group = "live_flags", help_heading = "Live view")]
    pub live_bin_px: u32,

    /// Most tokens generated per prompt.
    #[arg(
        long,
        default_value_t = 400,
        group = "live_flags",
        help_heading = "Live view"
    )]
    pub live_max_tokens: usize,

    /// Sampling temperature for generation (0 = greedy).
    #[arg(
        long,
        default_value_t = 0.7,
        group = "live_flags",
        help_heading = "Live view"
    )]
    pub live_temp: f32,

    /// Text each bin's baseline brightness is measured on (default: the
    /// bundled probe text).
    #[arg(
        long,
        value_name = "PATH",
        group = "live_flags",
        conflicts_with = "live_no_calibration",
        help_heading = "Live view"
    )]
    pub live_calibration: Option<PathBuf>,

    /// Skip calibration; the viewer learns a running baseline instead.
    #[arg(long, group = "live_flags", help_heading = "Live view")]
    pub live_no_calibration: bool,

    /// Run on the CPU even when a GPU is available.
    #[arg(long, group = "live_flags", help_heading = "Live view")]
    pub live_cpu: bool,

    /// Don't open the viewer in the browser.
    #[arg(long, group = "live_flags", help_heading = "Live view")]
    pub live_no_open: bool,

    /// Write a live view that runs the model in the browser, on WebGPU,
    /// instead of serving one: the rendered viewer plus `live/` (the engine
    /// as WebAssembly and the calibration baseline). The page streams the
    /// weights from the Hugging Face Hub, so MODEL must be a public `org/name`
    /// in the local Hugging Face cache; its revision is pinned.
    #[arg(
        long,
        value_name = "DIR",
        group = "live_flags",
        conflicts_with = "live_viewer",
        help_heading = "Live view"
    )]
    pub live_out: Option<PathBuf>,

    /// Deploy that browser live view to a Hugging Face Space (namespace/repo),
    /// from `--live-out` or a temporary directory.
    #[arg(
        long,
        value_name = "SPACE",
        group = "live_flags",
        conflicts_with = "live_viewer",
        help_heading = "Live view"
    )]
    pub live_space: Option<String>,

    /// Serve for a hosted Space: bind every interface (with `--live-port`,
    /// e.g. 7860), queue visitors' prompts (one waiting per visitor) instead
    /// of replacing the running one, let each viewer pace its own view, and
    /// send each viewer at most 4 frames per second, gzipped.
    #[arg(
        long,
        group = "live_flags",
        conflicts_with_all = ["live_out", "live_space"],
        help_heading = "Live view"
    )]
    pub live_public: bool,
}

impl ModelArgs {
    /// The flattened byte-only [`arbvis::Args`] half, for the call into
    /// `arbvis::run`. The model-side flags are read off the struct separately
    /// (by [`crate::register_all`]) to construct the source providers and set
    /// the registry's layout mode.
    pub fn into_arbvis_args(self) -> arbvis::Args {
        self.arbvis
    }

    /// Resolve the `--probe` family into a [`ProbeOpts`]. The `--probe-*`
    /// overrides imply `--probe`; bare `--probe` uses the bundled default text.
    pub fn probe_opts(&self) -> ProbeOpts {
        let source = if let Some(text) = &self.probe_text {
            ProbeSource::Text(text.clone())
        } else if let Some(file) = &self.probe_file {
            ProbeSource::File(file.clone())
        } else if let Some(url) = &self.probe_url {
            ProbeSource::Url(url.clone())
        } else {
            ProbeSource::Default
        };
        // `--probe` plus any source override turns it on; without any of them
        // `enabled = self.probe` (false unless the bare flag was passed).
        let enabled = self.probe
            || matches!(
                source,
                ProbeSource::Text(_) | ProbeSource::File(_) | ProbeSource::Url(_)
            );
        ProbeOpts { enabled, source }
    }

    /// The `--live` family as [`LiveOpts`], or `None` without `--live`.
    /// Resolving MODEL can fail (not a directory and not in the HF cache).
    pub fn live_opts(&self) -> Option<anyhow::Result<LiveOpts>> {
        let model = self.live.as_deref()?;
        let calibration = match (&self.live_calibration, self.live_no_calibration) {
            (_, true) => Calibration::Off,
            (Some(p), false) => Calibration::File(p.clone()),
            (None, false) => Calibration::Default,
        };
        Some(resolve_model_dir(model).map(|dir| LiveOpts {
            model: dir,
            name: model.to_string(),
            viewer: self.live_viewer.clone(),
            port: self.live_port,
            bin_px: self.live_bin_px as usize,
            max_tokens: self.live_max_tokens,
            temp: self.live_temp,
            calibration,
            cpu: self.live_cpu,
            open: !self.live_no_open,
            out: self.live_out.clone(),
            space: self.live_space.clone(),
            three_d: self.arbvis.three_d(),
            public: self.live_public,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn parse<const N: usize>(args: [&str; N]) -> Result<ModelArgs, clap::Error> {
        parse_slice(&args)
    }

    fn parse_slice(args: &[&str]) -> Result<ModelArgs, clap::Error> {
        ModelArgs::try_parse_from(std::iter::once("modelweightvis").chain(args.iter().copied()))
    }

    #[test]
    fn live_flags_resolve_into_opts_and_require_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let m = dir.path().to_str().unwrap();
        let a = parse([
            "--live",
            m,
            "--live-viewer",
            "v",
            "--live-port",
            "9000",
            "--live-no-calibration",
        ])
        .unwrap();
        let o = a.live_opts().unwrap().unwrap();
        assert_eq!((o.port, o.bin_px, o.max_tokens), (9000, 32, 400));
        assert_eq!(o.viewer.as_deref(), Some(Path::new("v")));
        assert!(matches!(o.calibration, Calibration::Off) && !o.cpu && o.open);
        let o = parse(["--live", m, "--live-no-open"])
            .unwrap()
            .live_opts()
            .unwrap()
            .unwrap();
        assert!(o.viewer.is_none() && !o.open, "--live-viewer is optional");
        assert_eq!(o.name, m);
        let a = parse([
            "--live",
            m,
            "--live-viewer",
            "v",
            "--live-calibration",
            "c.txt",
        ])
        .unwrap();
        assert!(matches!(
            a.live_opts().unwrap().unwrap().calibration,
            Calibration::File(_)
        ));
        assert!(parse(["hf://x/y"]).unwrap().live_opts().is_none());
        for orphan in [
            &["--live-port", "1", "hf://x/y"][..],
            &["--live-cpu", "hf://x/y"],
            &["--live-viewer", "v", "--out", "o", "hf://x/y"],
            &["--live-no-open"],
        ] {
            assert!(
                parse_slice(orphan).is_err(),
                "{orphan:?}: --live-* needs --live"
            );
        }
        for render in [
            &["hf://x/y"][..],
            &["--out", "o"],
            &["--space", "u/s"],
            &["--regen-html", "d"],
            &["--moe", "x"],
        ] {
            let mut argv = vec!["modelweightvis", "--live", m];
            argv.extend_from_slice(render);
            assert!(
                ModelArgs::try_parse_from(argv).is_err(),
                "--live renders nothing, so {render:?} must be refused"
            );
        }
        assert!(parse(["--live", m, "--live-viewer", "v", "--live-bin-px", "0"]).is_err());
        let o = parse(["--live", m, "--live-out", "o", "--live-space", "u/s"])
            .unwrap()
            .live_opts()
            .unwrap()
            .unwrap();
        assert_eq!(
            (o.out.as_deref(), o.space.as_deref()),
            (Some(Path::new("o")), Some("u/s"))
        );
        assert!(
            parse(["--live", m, "--live-out", "o", "--live-viewer", "v"]).is_err(),
            "a browser bundle renders its own viewer"
        );
        assert!(parse(["--live-out", "o", "hf://x/y"]).is_err());
        let o = parse(["--live", m, "--3d"]).unwrap().live_opts().unwrap().unwrap();
        assert!(o.three_d, "--live lights the 3D viewer with --3d");
        assert!(!parse(["--live", m]).unwrap().live_opts().unwrap().unwrap().three_d);
        let missing = parse(["--live", "no/such-model-here"]).unwrap();
        assert!(missing.live_opts().unwrap().is_err());
    }

    #[test]
    fn defaults_match_documented_choices() {
        let a = parse(["hf://x/y"]).unwrap();
        assert!(matches!(a.diff_metric, DiffMetricArg::Rms));
        assert!(matches!(a.summary_stat, SummaryStatArg::Rms));
        assert!(matches!(a.moe_norm, MoeNormArg::Percentile));
        assert!(matches!(a.layout, LayoutArg::Arch));
        assert_eq!(a.cka_sample, 128);
        assert!(a.moe.is_none() && !a.finetune && !a.no_finetune);
        let o = a.probe_opts();
        assert!(!o.enabled);
        assert!(matches!(o.source, ProbeSource::Default));
    }

    #[test]
    fn from_impls_map_every_variant() {
        assert_eq!(DiffMetric::from(DiffMetricArg::Rms), DiffMetric::Rms);
        assert_eq!(DiffMetric::from(DiffMetricArg::AbsLog), DiffMetric::AbsLog);
        assert_eq!(DiffMetric::from(DiffMetricArg::Exact), DiffMetric::Exact);

        assert_eq!(SummaryStat::from(SummaryStatArg::Rms), SummaryStat::Rms);
        assert_eq!(SummaryStat::from(SummaryStatArg::Frobenius), SummaryStat::Frobenius);
        assert_eq!(SummaryStat::from(SummaryStatArg::MeanAbs), SummaryStat::MeanAbs);
        assert_eq!(SummaryStat::from(SummaryStatArg::Sparsity), SummaryStat::Sparsity);

        assert_eq!(crate::data::MoeNorm::from(MoeNormArg::Max), crate::data::MoeNorm::Max);
        assert_eq!(
            crate::data::MoeNorm::from(MoeNormArg::MinMax),
            crate::data::MoeNorm::MinMax
        );
        assert_eq!(
            crate::data::MoeNorm::from(MoeNormArg::Percentile),
            crate::data::MoeNorm::Percentile
        );

        assert_eq!(LayoutMode::from(LayoutArg::Arch), LayoutMode::Forced("arch"));
        assert_eq!(LayoutMode::from(LayoutArg::Hilbert), LayoutMode::Hilbert);
    }

    #[test]
    fn probe_opts_resolve_source_overrides() {
        let o = parse(["--moe", "m", "--probe-text", "hi"]).unwrap().probe_opts();
        assert!(o.enabled);
        assert!(matches!(o.source, ProbeSource::Text(t) if t == "hi"));

        let o = parse(["--moe", "m", "--probe-file", "p.txt"]).unwrap().probe_opts();
        assert!(o.enabled);
        assert!(matches!(o.source, ProbeSource::File(f) if f == Path::new("p.txt")));

        let o = parse(["--moe", "m", "--probe-url", "hf://x/y"]).unwrap().probe_opts();
        assert!(o.enabled);
        assert!(matches!(o.source, ProbeSource::Url(u) if u == "hf://x/y"));
    }

    #[test]
    fn bare_probe_enables_with_default_source() {
        let o = parse(["--moe", "m", "--probe"]).unwrap().probe_opts();
        assert!(o.enabled);
        assert!(matches!(o.source, ProbeSource::Default));
    }

    #[test]
    fn probe_overrides_are_mutually_exclusive() {
        assert!(parse(["--moe", "m", "--probe-text", "t", "--probe-file", "f"]).is_err());
        assert!(parse(["--moe", "m", "--probe-file", "f", "--probe-url", "u"]).is_err());
        assert!(parse(["--moe", "m", "--probe-text", "t", "--probe-url", "u"]).is_err());
    }

    #[test]
    fn probe_flags_require_moe() {
        let err = match parse(["--probe"]) {
            Err(e) => e,
            Ok(_) => panic!("--probe without --moe should fail"),
        };
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
        assert!(parse(["--probe-text", "t"]).is_err());
        assert!(parse(["--probe-url", "u"]).is_err());
    }

    #[test]
    fn finetune_family_requires_diff_and_excludes_itself() {
        assert!(parse(["--finetune"]).is_err());
        assert!(parse(["--no-finetune"]).is_err());
        assert!(parse(["--finetune", "--no-finetune", "--diff", "a", "b"]).is_err());
        // Each accepted individually when --diff is present.
        assert!(parse(["--diff", "a", "b", "--finetune"]).is_ok());
        assert!(parse(["--diff", "a", "b", "--no-finetune"]).is_ok());
    }

    #[test]
    fn moe_conflicts_with_diff_and_finetune_flags() {
        assert!(parse(["--moe", "m", "--diff", "a", "b"]).is_err());
        assert!(parse(["--moe", "m", "--finetune"]).is_err());
        assert!(parse(["--moe", "m"]).is_ok());
    }

    #[test]
    fn cka_sample_range_is_enforced() {
        assert!(parse(["--moe", "m", "--cka-sample", "15"]).is_err());
        assert!(parse(["--moe", "m", "--cka-sample", "4097"]).is_err());
        assert_eq!(parse(["--moe", "m", "--cka-sample", "16"]).unwrap().cka_sample, 16);
        assert_eq!(parse(["--moe", "m", "--cka-sample", "4096"]).unwrap().cka_sample, 4096);
    }

    #[test]
    fn value_enum_flags_parse_choices_and_reject_unknown() {
        let a = parse(["--layout", "hilbert", "--diff-metric", "exact"]).unwrap();
        assert!(matches!(a.layout, LayoutArg::Hilbert));
        assert!(matches!(a.diff_metric, DiffMetricArg::Exact));
        let a = parse(["--summary-stat", "sparsity", "--moe-norm", "min-max"]).unwrap();
        assert!(matches!(a.summary_stat, SummaryStatArg::Sparsity));
        assert!(matches!(a.moe_norm, MoeNormArg::MinMax));
        assert!(parse(["--diff-metric", "nonsense"]).is_err());
    }

    #[test]
    fn into_arbvis_args_consumes_and_yields_inner_args() {
        let a = parse(["--moe", "m", "--layout", "hilbert"]).unwrap();
        let inner = a.into_arbvis_args();
        // The model-side flags live on the outer struct; the inner half is the
        // flattened arbvis::Args. arbvis::Args fields are byte-view only; just
        // confirm the call compiles and returns a movable value.
        let _ = inner;
    }
}
