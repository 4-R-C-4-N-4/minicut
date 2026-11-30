# Developing MiniCut

User-facing install and use are in the [README](../README.md). This page covers the factory, the tests, the evaluation and training.

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Factory: generate verifiable fixtures + manifests
python -m factory.generate --out factory/fixtures --all
python -m factory.verify_fixtures --root factory/fixtures

# 2. Wrapper and CLI tests: hand-written JSON, no model needed
python -m pytest tests/ -q

# 3. One edit by hand (from a workdir containing clip.mp4)
python - <<'PY'
from pathlib import Path
from minicut.wrapper import edit
print(edit({"tool": "trim", "input": "clip.mp4", "start": 12.0, "end": 27.0}, Path("workdir")))
PY
```

`minicut --call '{"tool": "trim", ...}' clip.mp4` runs a fixed call through the CLI without a model.

## Output policy

MiniCut leaves source clips unchanged and gives each successful edit a new file. The wrapper ignores model-proposed output names, renders privately, then publishes the verified result under an unused name without copying it again. Handled failures and timeouts do not publish a derivative. Verification checks the selected operation, not whether the model understood the request.

By default, derivatives go in the workdir. Pass `output_dir=Path(...)` to `edit()` to put them on another drive. Publication requires a destination filesystem that supports hard links. There is no in-place or automatic deletion mode.

## Development eval and training

See [progress](../PROGRESS.md), the [pre-GPU plan](pre-gpu-plan.md), the [training runbook](../training/README.md) and the [benchmark board](../eval/PILOT_BOARD.md). The existing eval inputs are frozen.

```bash
# Sanity: prove harness + cases execute (NOT a baseline)
python -m eval.run_eval --all --backend oracle --out "$(mktemp -d)"

# Real baseline (needs llama-server + MiniCPM5-2B GGUF)
python -m eval.run_eval --all --backend http --label baseline_intent_v2 --out eval/results

# Release benchmark controls (CPU)
python -m eval.release controls
```

Releases: [docs/release/](release/) holds the evidence behind each published model (training run, development and release results, data provenance). The model card source is `release/huggingface/README.md`.

## Layout

- `minicut/`: probe, validate, build, run, verify, wrapper, grammar, prompts, CLI, `release.py` (setup/serve/demo and the pinned model files)
- `factory/`: fixture generator + fixture verifier
- `config/tools.yaml`: tool registry (source of truth)
- `tests/`: wrapper, CLI, dataset, training and benchmark tests
- `training/`: dataset builders, LoRA trainer, pilot factory, released training data
- `eval/`: 200 development cases (frozen), `eval/release/` 38-case release benchmark
- `crates/`: Rust port in progress. `minicut-core` (Verus-verified validate, edit meaning, intent labels, clock, atempo, clarify) and the `minicut` binary (`grammar`, `validate`, `label`, `meaning`). See `docs/rust-port.md`; the Python tool is the shipped one.
