# MiniCut 1.0 model: release evidence

The released adapter is `minicut-v1-minicpm5-2b-lora.gguf`, SHA-256 `15a3406774eb85b81efaf0e325e23d05d5f6c25df7b3a798497ca6efa51a25e9`. It was produced at seed 1 by the qualification run `training/output/v3-label-repair-qualification-20261126-202203/`, which is local and gitignored. The files here are copied from that run.

| File | What |
|---|---|
| `qualification-plan.json` | Gates and seed-selection rule, written before any run: the lowest seed is selected if all three seeds pass the development gate, and only that seed runs the release benchmark |
| `qualification-summary.json` | Outcome: all 3 seeds passed development; seed 1 released 34/38 vs 25/38 stock, with no stock pass lost and all sources unchanged |
| `train-run.json` | Training run record (recipe, data SHA-256, steps, time, GPU) |
| `dev-comparison.json` | Seed 1 vs stock on the 200 development cases (189 vs 167) |
| `dev-comparison-s2.json`, `dev-comparison-s3.json` | The other seeds (188, 178), which were not released |
| `release-identity.json` | Hashes of everything that produced the release result (base, adapter, server, prompts, grammar, eval inputs, release roster) |
| `release-reference.graded.json`, `release-stock.graded.json` | Per-case release grades |
| `label-repair-provenance.md`, `label-repair-manifest.json`, `repair.py` | The 13-row label repair applied to `train_verified_v3.jsonl` to produce `training/train_verified_v3_repaired.jsonl` (SHA-256 `f53eeede…`) |

Paths inside the JSON files are from the training machine.

Training data: `training/train_verified_v3_repaired.jsonl`. Its metadata is `training/train_verified_v3_meta.jsonl`, unchanged by the repair.

Runtime: the evaluated prompts and grammar are byte-identical in 1.0.0 (`minicut/llm/prompts.py` `62d4d0af…`, `minicut/grammar/minicut.gbnf` `efa79693…`, as pinned in `release-identity.json`).
