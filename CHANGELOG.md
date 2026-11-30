# Changelog

## 1.0.0 (2026-11-30)

First release with a trained model.

- **Model:** [4rc4n4/minicut-minicpm5-2b-GGUF](https://huggingface.co/4rc4n4/minicut-minicpm5-2b-GGUF), `minicut-v1-minicpm5-2b-lora.gguf` (SHA-256 `15a34067…`). It is a LoRA adapter on the stock MiniCPM5-2B Q4_K_M (openbmb, SHA-256 `ec2d5801…`).
  - Release benchmark: 34/38, against 25/38 for stock (9 wins, 0 losses).
  - Development: 189/200, against 167/200 for stock.
  - It is the preselected seed 1 of the verified v3 label-repair recipe (`training/train_verified_v3_repaired.jsonl`). Evidence is in `docs/release/v1/`.
- **`minicut setup`:** downloads the base and the adapter, checks both SHA-256 pins, finds `llama-server` and writes `~/.config/minicut/config.json`. Options: `--cpu`, `--port`, `--base`/`--adapter` for local copies, `--stock`.
- **`minicut serve`:** runs llama-server with the evaluated flags (`--jinja -c 2048 -np 1 -ngl all --lora …`).
- **`minicut demo [DIR]`:** writes a 30-second practice clip and prints requests to try. Each printed request was checked against the released model.
- Requests go to the `minicut serve` port by default once setup has run. `--llm-url` and `MINICUT_LLM_URL` still override it.
- `minicut --version`.
- Packaging: Apache-2.0 licence metadata, project URLs, and the phrasebook shipped as package data.
- README rewritten for users. Developer docs moved to `docs/DEVELOPMENT.md`.

## 0.1.0

Python CLI with the stock model, the wrapper, the 200-case development eval, the 38-case release benchmark, and the Verus-verified Rust core (phases 0, 1 and 3).
