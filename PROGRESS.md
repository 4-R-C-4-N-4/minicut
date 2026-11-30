# MiniCut progress

## 1.0.0 release (model + setup/serve/demo)

- Released model: the qualified reference (verified v3 13-label repair, seed 1, preselected), unchanged bytes. The adapter is `minicut-v1-minicpm5-2b-lora.gguf` (SHA `15a34067…`) on openbmb's stock Q4_K_M (SHA `ec2d5801…`, pinned revision `8ad02b78…`). Release benchmark 34/38 vs 25/38 stock; development 189/200 vs 167/200. Evidence: `docs/release/v1/`. Card: `release/huggingface/README.md`.
- `minicut setup` (pinned, hash-checked downloads; config), `minicut serve` (evaluated llama-server flags) and `minicut demo`. Requests default to the configured server. Every printed demo request and README example was checked against the released adapter before release.
- Training data committed: `training/train_verified_v3_repaired.jsonl` (`f53eeede…`).

## Pruning, phase 1: closed (PR #10)

- **Result:** the smallest passing depth tested is 38 layers (pairwise fusion, 188/200 BF16); 36 failed (184, 2 new inversions). See [the phase 1 conclusion](docs/pruning-spec.md#67-phase-1-conclusion). The depth ladder is closed: at Q4_K_M four layers are ~113 MB (7%) of the shipped 1.56 GB base, so depth alone cannot make MiniCut meaningfully smaller.
- **Next (planned, separate PR):** vocabulary trimming (the two vocab matrices are 370 MB, 24% of the Q4_K_M file) and lower-bit quantization of the shipped artifact, both scored against the 1.0 release.
- The repaired full-size reference qualified (and shipped as 1.0.0); S2 passed the engineering smoke but failed quality. See [teacher identity](docs/pruning-spec.md#11-teacher-identity-and-scoring) and [completed diagnostics](docs/pruning-spec.md#65-what-the-completed-diagnostics-showed).
- BF16 fusion scored 189, 188, and 184/200 at 40, 38, and 36 layers. The 36-layer candidate failed the dev gate; keep 38 as the diagnostic baseline, not the shipping model.
- The [live activation screen](docs/pruning-spec.md#66-live-activation-and-bypass-screen-diagnostic-not-a-ladder-rung) separates model prefill from cached decode. It does not change media encode/decode, train weights, or authorize release evaluation.

## Rust port, Phase 3: verified training labels (implemented on `phase3-labels`; review pending; GPU experiment not run)

- **Core:** the public API is total (`check_core_api.py` in CI), plus `try_label`, `pct_of`, `scale_half`/`scale_quarter`, speed percentages, `to_secs`, `kept_intervals`, `flip`/`readings_disagree`. `scripts/verus.sh` → 38 verified, 0 errors; `scripts/mutate_core.sh` → stable under seeds 0–9, 24/24 killed.
- **Generator:** `minicut label` (intent-first rows) plus the reviewed tables in `docs/templates.md` (templates, ambiguous wording, vocabulary, clarify requests). Ambiguous requests become clarify rows that offer our phrasings (Ivy's rule, P3-D11).
- **Dataset:** `training/train_verified_v1.jsonl` (2,319 rows, pilot-matched mix, SHA `4a787fa2…`; reproducible from debug and release builds). Freeze gate: 4,454 candidates → 2,319 (`training/train_verified_v1_stats.json`). Regenerated after the PR #5 dataset audit, which removed 6 "540p" rows (16:9 assumption, P3-D12).
- **Acceptance (all PASS):** pilot filters 0 drops (48 per-row-verified clock exemptions); `validate.py` 2,319/2,319; llama.cpp grammar parse 2,319/2,319; tokenizer preflight (max 649, min supervised 26); release-grader meaning 16/16.
- **Found while landing:**
  - Labels that are correct but need hidden clip facts (last-N, percentages, relative size): excluded from tool rows (P3-D12), guarded by a one-prompt-one-target test.
  - The freeze gate lacked the combo-pool rule; added.
  - The acceptance preflight could never pass (missing `--base`); fixed.
  - Reused v1 ids `concat_t4` (word-for-word held-out `concat_h3`) and `train_scale_x1` (up/down by tuple order) corrected in the table.
- **Python tests:** 86 passed. **Rust:** 0 warnings; `cargo test` green.
- **GPU exit experiment (2026-11-24, `eval/PILOT_BOARD.md`):** matched pilot on `train_verified_v1`, gate **PASS** (26 gains / 2 regressions, keep/remove 52→61, 0 new inversions). On today's grader it **ties** the v1 pilot at 191/200 (agreeing on 198 cases). It fixes v1's keep/remove inversion (paraphrase-008) but over-clarifies one unambiguous held-out wording (paraphrase-015) and parrots the generator's fixed example numbers ("5 to 12 seconds"). One seed, so no claimed improvement.
- **Grader drift found:** the 2026-11-22 no-op rule changed 6 stock verdicts after the v1 pilot was graded, so its old 197 is not comparable. The re-grade replays saved predictions (exact on the new run, 400/400).
- **Clarify slots + seed sweep (`eval/PILOT_BOARD.md`):** `train_verified_v2` replaces the fixed "5 to 12" suggestion example with slots (test: no missing-argument question contains a number the user did not say). Seeds 1–3 for both datasets:
  - v1 data: 188–191, and a new keep/remove inversion at every seed (4/4).
  - verified data: 0 inversions (0/4) and 190–191, except one collapse at v2 seed 1 (175, 18 unnecessary "keep or remove?" clarifies on plain keep/remove requests).
  - No reliable score difference.
- **Near-miss pairs (`train_verified_v3`):** each ambiguous clarify row ships with unambiguous partners (same file, same seconds), and the gate keeps partners only with their anchor. Seeds 1–3 gave 182 / 191 / 180, which **did not stabilise** (v2: 175 / 190 / 190). Every weak verified run flips the dev prompt "cut the first 10 seconds off clip.mp4" (4 dev cases) into a clarify. Verified data still has 0 new inversions in 7/7 runs.
- **Phrasebook (Ivy, 2026-11-25: "don't deliberately confuse the model"; plan `docs/plans/2026-11-25-phrasebook.md`):**
  - Keep vs remove has one rule: wording that names the result keeps it, wording that names a part removes it.
  - "cut the first N seconds of X" is a cut. No keep/remove ambiguity rows remain.
  - `minicut --help` prints the phrasebook.
  - `train_verified_v4`: all acceptance checks PASS, and the phrasebook agrees with all 674 trim/cut labels.
- **Phrasebook sweep (v4, seeds 1–3): 180 / 186 / 186, mean 184.0** (v1 data 189.3, v2 185.0, v3 184.3).
  - It did not help, and inversions returned at 2 of 3 seeds.
  - The new unsupported rows (all offering "mute X") spread to real mute requests.
  - Across versions, only verified data over-clarifies (v1: 0/0/0). Its clarify targets are twice as long and always quote a full tool request ("For example: …"); that is the leading hypothesis.
- **Short questions (`train_verified_v5`, seeds 1–3): 179 / 188 / 192, mean 186.3** (board: `eval/PILOT_BOARD.md`).
  - Clarify questions are v1-style (median 40 characters, no example request); only the v1 "make X quiet" unsupported row remains.
  - No trim or cut_out request over-clarified at any seed, so the long example-quoting targets look like the keep/remove over-clarify cause.
  - Seed 3 (192, 0 unnecessary clarifies) is the best verified run; the mean is still below v1 data (189.3).
  - Remaining: mute requests answered with mute/extract_audio clarifies (13 at seed 1), and the two v4 inversions returned at seed 2 (gate fail).
- **Next (decision):** compare mute and extract_audio rows between v1 and v5 data; more seeds before trusting 2–3 point mean differences.

## Rust port, Phase 3: plan notes

- Plan: [docs/plans/2026-11-24-rust-port-phase3.md](docs/plans/2026-11-24-rust-port-phase3.md). Meaning first: a sampled intent is rendered through a reviewed template table, and the label comes only from the proved `try_label`. A Python freeze gate drops but never edits. Rows keep the pilot format.
- Verified core spiked (not committed): `try_label`, `pct_of`, `scale_half`/`scale_quarter`, speed percentages, `to_secs` and `kept_intervals`. 35 verified, 0 errors under 10 SMT seeds; 10/10 data-generation mutants killed; passes on stock Rust 1.99. A core rebuilt only from the plan's code blocks gives the same result.
- Found while spiking: (1) Verus does not enforce `requires` on unverified callers, so the core's public API must be total. `scripts/check_core_api.py` flags `label` and `atempo_stages` on this branch (latent; the app calls neither); this is Task 3.1. (2) A variable-divisor scale proof passed seeds 0, 2 and 3 and failed 1 and 7, so the stability check widens to seeds 0–9. (3) Existing wording traps: `trim_t4` "cut X down to" means keep; "the middle" is false when start = 0; v1 labelled "trim the first 25%" as keep-first.

## Rust port, Phases 0–1: verified core + `grammar`/`validate` (branch `rust-port`)

- State: implemented and independently reviewed (spec PASS; quality APPROVED; proof-soundness review found unconstrained `kept_ms` arms and a position-blind label spec, both fixed below). Not merged. The Python tool is still the shipped one; no Python file changed.
- `crates/minicut-core`: entirely inside `verus!`, integer units (ms, per-mille), no I/O. Proved: `validate == accepted` (well-formed + no-op rule), trim/cut_out partition, intent→label keeps meaning and the keep/remove contract, lossless mm:ss clock, atempo stages in range and within 0.001×, clarify `missing` = required − provided, speed keeps ⌊duration/factor⌋ (faster is shorter), and the other single-input edits keep the full duration. Labels are proved point-wise: every source instant survives exactly when the request says so. `scripts/verus.sh` → 21 verified, 0 errors (Verus `0.2026.11.22.1ce6a59`, check-time only).
- `scripts/mutate_core.sh`: the core verifies standalone under SMT seeds 0 1 2 3 7, and 12/12 planted bugs are rejected: keep/remove inversion, remove-last labelled as remove-first, mm:ss fraction loss, clarify listing provided args, off-by-one label, zero-length trim, odd dims, speed-1x no-op, speed meaning inverted, mute duration, and two atempo faults. The script aborts if the baseline does not verify, so a broken toolchain cannot fake kills.
- Found in review: `kept_ms`'s speed and duration-preserving arms were unconstrained (a speed inversion verified 16/0), and the label spec checked only amount and tool family, so "remove the last 5 s" mislabelled as "remove the first 5 s" verified. Both are now proved and guarded by mutants. Concat's meaning is explicitly not proved yet (Phase 2).
- Found while landing: the first atempo bound, which had division in its `ensures`, verified only when the clarify section followed it. Replaced with a division-free bound; the seed/standalone check now guards this class.
- `crates/minicut`: `minicut grammar` rule lines equal the golden from closed PR #3 (`b460cfd`), which llama.cpp's validator accepted for 1262/1262 corpus and eval targets (run locally, not in CI). `minicut validate` is a strict wire layer and the single float→integer boundary. 11 Rust tests on stock stable (1 core, 1 grammar golden, 8 validate boundary including duplicate-key rejection, 1 batch robustness).
- `scripts/parity_validate.py`: 20,000 sampled calls, 0 unexpected mismatches against `validate.py`. 75 hits of the one named divergence (an extra `inputs` key on single-input tools; Rust rejects it). A planted 10 ms tolerance drift is caught (20 mismatches, exit 1), while Verus still passes: proofs check code = spec, parity checks spec = shipped behaviour.
- PR review (4 inline notes) addressed: `--batch` scores a malformed row as a rejection instead of panicking; parity now samples `output` (planting a skipped output check is caught: 526 mismatches) and runs seeds 0 and 1 in CI; `label` not promising acceptance is answered by Phase 3's `try_label`.
- CI (`.github/workflows/ci.yml`): python (pytest + release controls), rust (fmt, tests, parity), verus (verify + mutation). First run is on the PR.
- Next: Phase 2, the binary (probe, argv, run, verify, publish, CLI), gated on release controls through the Rust editor. See [docs/rust-port.md](docs/rust-port.md).

## CLI with stock model

- `minicut REQUEST FILE...` (`minicut/cli.py`, packaged as a console script): asks local llama.cpp for one tool call, binds it to the given files, validates against ffprobe, then renders one verified derivative, or previews with `--preview`. `--output-dir`, `--json`, exit codes in README. The model client is shared with the dev eval (`minicut/llm/client.py`).
- `validate()` now rejects edits that would change nothing (trim covering the whole clip, speed 1x, scale to current size). No dev, release or pilot label is a no-op.
- Fresh wheel install outside the source tree, then real stock MiniCPM5-2B Q4_K_M on llama.cpp `01818e495` (RTX 3090), base and short fixtures: remove 5–12s, scale 640x360, a.mp4-then-b.mp4 concat and preview were correct. Impossible 20–45s on 30s was rejected. "make clip.mp4 shorter" came back as a whole-clip trim and was rejected as a no-op instead of rendering. "keep only 5 to 12 seconds" came back as keep 0–12s, with or without the filename in the request; the plan line shows it. Sources were byte-identical in all 8 runs; no files were written for rejections or preview.
- 55 tests pass; release controls still pass. `nvidia-smi` currently fails with a driver/library version mismatch (CUDA itself works); a reboot should clear it.

## Release benchmark (frozen, controls only)

- `eval/release/`: 38 pinned cases separate from the 200 development cases and training data — 16 keep/remove, 8 ambiguous, 6 distinct-file concat orders, 8 other tools — on three new synthetic fixtures. Each attempt is graded separately on intent (the output's measured effect versus the expected edit) and source preservation (SHA-256).
- `python -m eval.release controls` passed: 38/38 expected outcomes pass both axes; 30/30 wrong-but-executable edits, 30/30 needless clarifications and 8/8 guessed edits fail intent; sources unchanged in all 114 attempts. Changed, truncated and duplicated rosters are rejected, as is a source-modifying editor. No model has been scored on it.

## Derivative-only output

- `wrapper.edit()` stages and verifies renders before atomic no-replace
  publication; handled failures clean staging. `output_dir` is a trusted
  application setting, not a tool argument. Sources are never render targets.
- CPU suite: 38 passing, including a real source checksum, a publication
  collision, a dangling destination symlink, and failed-render cleanup.

## Pre-GPU readiness

- Base: `40023e6` on `main`; historical v1 corpus, frozen development inputs, and baseline artifacts are preserved.
- Before changes: 22 CPU tests pass after fixture generation. Baseline v3's 191/200 measures legacy wrapper success, not fulfillment of the requested edit. The 160/200 strict-label diagnostic still inherits imperfect frozen labels.
- CPU gate passed: 28 tests, 40/40 sampled pilot labels through FFmpeg, and 200/200 oracle cases under `intent_v2` (50 per split). Oracle results validate the harness, not model quality.
- The reproducible pilot has 2,319 unique JSON-only requests. Offline preflight with cached MiniCPM5-2B revision `42433e90dad95123ab87729fd7011e7110629556` checked every row (max sequence 625 tokens, min supervised suffix 26 tokens). Data SHA-256: `5f7d9b1d1325ebfa6f848c473dda1f3f2f6b9bf342409cdf2e22db648fecca02`.
- GPU smoke passed on the RTX 3090: the real MiniCPM5-2B checkpoint completed three BF16 optimizer steps with finite losses and changed LoRA B weights. The adapter converted to GGUF and loaded at scale 1 with the local Q4_K_M base on llama.cpp `01818e495`. For one trim request, all 569 prompt tokens matched HF and the server returned the correct JSON call.
- Smoke artifacts: `training/output/gpu-smoke-20261121-135102/` (`train.log`, `adapter/run.json`, `convert.log`, `gguf.sha256`, `serve.json`). The smoke checked training and serving, not model quality or full-run VRAM.
- Pilot launched on the RTX 3090 in `training/output/pilot-20261121-191106/` with microbatch 2, accumulation 2, seed 42, up to 100 updates and a 15-minute wall cap. Intermediate saves are every 25 updates. The matched comparison uses the 200 development cases, not a release suite. Gate: positive net task gain, better trim/cut-out results, and no new keep/remove inversion.
- Pilot training completed all 100 updates in 112 seconds. Matched development score: 173/200 stock, 197/200 tuned (27 gains, 3 regressions); keep/remove improved from 54/64 to 63/64. The new isolate-to-cut inversion failed the predeclared gate. Keep stock as default. See [the benchmark board](eval/PILOT_BOARD.md) for the regression IDs and evidence.
- `training.factory` now has a bounded `pilot` command and a CPU-only `board` command. The staged train/export/compare workflow ran on hardware; `board` verified the real artifacts. No duplicate GPU run or release eval was started.

See [the pre-GPU plan](docs/pre-gpu-plan.md) for gates and next steps.
