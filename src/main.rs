//! Thin binary entrypoint for `modelweightvis`.
//!
//! Diverges from the byte-only `arbvis` binary on two axes:
//! - Uses `modelweightvis::ModelArgs` (clap-flatten of `arbvis::Args` + the
//!   tensor-aware flags `--moe`, `--probe`, `--finetune` / `--no-finetune`,
//!   `--diff-metric`, `--layout`) instead of `arbvis::Args` directly.
//! - Registers tensor-aware plugins (format parsers, arch + MoE summary / CKA
//!   layouts, tensor-diff source builder, arch leaf loader+renderer,
//!   `SourceMetaSidecarHook`, and the option-slot hooks) on top of the
//!   default registry via `register_all`.

use clap::Parser;

fn main() -> anyhow::Result<()> {
    let rt = arbvis::init()?;
    // Bind to a named local so the run-flag stays alive for the process
    // lifetime (drop stops the monitor). See `perf_monitor::spawn_if_enabled`.
    let _perf_monitor_stop = arbvis::perf_monitor_spawn_if_enabled();
    let model_args = modelweightvis::ModelArgs::parse();
    // `--live` serves the live importance view instead of rendering.
    if let Some(result) = modelweightvis::run_live(&model_args, &rt) {
        return result;
    }
    // `register_all` registers the tensor-aware plugins and wires every parsed
    // model-side flag (providers, layout mode, diff metric, finetune, probe)
    // into the registry. `run` then takes only the byte-only `arbvis::Args`.
    let mut registry = arbvis::Registry::with_defaults();
    modelweightvis::register_all(&mut registry, &model_args);
    rt.block_on(arbvis::run(model_args.into_arbvis_args(), registry))
}
