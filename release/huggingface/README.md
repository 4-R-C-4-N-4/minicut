---
license: apache-2.0
base_model: openbmb/MiniCPM5-2B
base_model_relation: adapter
library_name: gguf
pipeline_tag: text-generation
language:
- en
tags:
- gguf
- llama.cpp
- lora
- ffmpeg
- video-editing
- tool-calling
- minicut
---

# minicut-minicpm5-2b-GGUF

The model half of **[MiniCut](https://github.com/4-R-C-4-N-4/minicut)**: a local video editor that runs on your machine. You type a plain-English edit ("keep only 5 to 12 seconds"). MiniCut gets one JSON tool call from this model, checks it against `ffprobe`, runs a fixed `ffmpeg` command with no shell, and verifies the result. Each edit writes one new file, and source files are never modified.

This is a LoRA adapter for [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B), exported as a GGUF LoRA for llama.cpp. It runs on top of openbmb's stock Q4_K_M GGUF, and those exact bytes are what every number below was measured on.

> **This is not a chat model.** It was trained to answer MiniCut's system prompt and few-shot turns with exactly one JSON call (`trim`, `cut_out`, `concat`, `scale`, `speed`, `convert`, `extract_audio`, `mute` or `clarify`), constrained by MiniCut's GBNF grammar. MiniCut also supplies the files, checks and rendering. Use it through MiniCut.

## Use

Needs Python ≥ 3.11, `ffmpeg`/`ffprobe`, and [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`.

```bash
uv tool install git+https://github.com/4-R-C-4-N-4/minicut@v1.0.0   # or: pipx install git+...
minicut setup          # downloads both files below, checks their SHA-256, finds llama-server
minicut serve          # leave running (GPU by default; `minicut setup --cpu` for CPU)
minicut demo ~/minicut-demo && cd ~/minicut-demo
minicut "keep only 5 to 12 seconds of clip.mp4" clip.mp4
minicut "remove 5 to 12 seconds from clip.mp4" clip.mp4
minicut "make clip.mp4 twice as fast" clip.mp4
minicut "trim clip.mp4" clip.mp4                  # asks which seconds (exit code 3)
```

Each finished edit prints what actually ran, for example `done: remove 5.0-12.0s from clip.mp4 and keep the other 23.0s`. Read that line. Verification proves the file matches the plan, not that the model understood you. Add `--preview` to see the plan without writing anything.

## Files

| File | Where | Bytes | SHA-256 |
|---|---|---|---|
| **`minicut-v1-minicpm5-2b-lora.gguf`** (this repo) | MiniCut 1.0 adapter | 100,507,584 | `15a3406774eb85b81efaf0e325e23d05d5f6c25df7b3a798497ca6efa51a25e9` |
| `MiniCPM5-2B-Q4_K_M.gguf` | [openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) @ `8ad02b786ab8…` | 1,561,318,368 | `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd` |

`minicut setup` downloads both and refuses any file whose hash differs.

Serving and request settings (what `minicut serve` and the client use, and what every result below was measured with):
- `llama-server -m MiniCPM5-2B-Q4_K_M.gguf --lora minicut-v1-minicpm5-2b-lora.gguf --jinja -c 2048 -np 1 -ngl all`, adapter scale 1.0, llama.cpp `01818e495`.
- Each request carries MiniCut's system prompt and 8 few-shot turns (`minicut/llm/prompts.py`), the GBNF grammar (`minicut/grammar/minicut.gbnf`), `temperature 0`, `max_tokens 256` and `chat_template_kwargs: {"enable_thinking": false}`.
- Thinking must stay off. MiniCPM5-2B thinks by default, and then the reply has no tool call.

## Results

Both suites compare this adapter with the stock base. Each pair uses the same GGUF, server, prompt, grammar and decoding, on one RTX 3090. Grading checks intent: the measured effect of the published file, or the exact clarification fields, against the expected edit. Executing without error is not enough to pass.

### Release benchmark: 34/38 vs 25/38 stock

38 pinned cases with three synthetic clips. They are separate from the development cases and the training data, were frozen before this adapter was selected, and were run once on this exact file.

| Category | This adapter | Stock |
|---|---:|---:|
| Keep vs remove | 13/16 | 11/16 |
| Ambiguous (should ask) | 7/8 | 1/8 |
| Concat order (distinct files) | 6/6 | 5/6 |
| Other tools | 8/8 | 8/8 |
| **Total** | **34/38** | **25/38** |

- The adapter passed 9 cases that stock failed, and stock passed none that the adapter failed. An exact two-sided sign test gives p ≈ 0.004.
- Sources were byte-identical after all 76 attempts.
- The suite's controls pass: 38/38 expected outcomes; 30/30 wrong-but-executable edits, 30/30 needless clarifications and 8/8 guessed edits all fail grading.
- Misses: "take 4 to 11 seconds out of interview.mp4" kept 4–11 s instead of removing it. **This is one wrong file that reported `done`.** Two other keep/remove requests were answered with a question instead of an edit ("save the stretch between 2.5 and 7 seconds … and lose the rest", "I don't want seconds 1 to 5"). "make interview.mp4 a little shorter" asked, but not with the expected fields.

### Development suite: 189/200 vs 167/200 stock

There are 200 development requests in four splits of 50: seen templates, unseen combinations, unseen clips and unseen paraphrases. **They were iterated on during the project**, so read these as development numbers.

| Split | This adapter | Stock |
|---|---:|---:|
| Seen | 48/50 | 43/50 |
| Unseen combo | 47/50 | 39/50 |
| Unseen fixture | 49/50 | 44/50 |
| Unseen paraphrase | 45/50 | 41/50 |

Keep vs remove: 60/64 vs 52/64. There were 26 paired gains, 4 regressions and no new keep/remove inversions. Unnecessary clarifications: 1 vs 12 for stock. The median model call took 0.27 s.

### Caveats

- **One of three seeds.** The recipe was trained at seeds 1, 2 and 3: 189, 188 and 178 on development. All three passed the predeclared development gate. Seed 1 was chosen by a rule written beforehand (lowest seed, if all three pass), not by best score, and only seed 1 ran the release benchmark. The weakest seed over-asked on plain requests (18 unnecessary clarifications), so the recipe is not yet stable across seeds.
- **It can produce the wrong edit and report success.** On release that happened once: remove was read as keep. On development, "take the 5 to 10 second bit out of clip.mp4" became an audio extraction. MiniCut always prints the plan it ran, `--preview` shows it before anything is written, and sources are never modified.
- **Known weak spots** (checked against this file after release scoring):
  - removal verbs it was not trained on: "snip 2 to 8 seconds from X" and "take 4 to 11 seconds out of X" are read as **keep**. "remove", "delete", "drop", "cut … out", "cut … off", "take … off" and "take out …" all worked;
  - other unusual removal wordings ("X without seconds 2 to 8", "I don't want …", "… and lose the rest") get a question instead of an edit;
  - "silence X" gets a question. Volume requests ("make X quieter") get a question asking for a dB level MiniCut cannot apply;
  - `720p` on a portrait clip (the expected label assumes 16:9 landscape);
  - asking a mute-vs-extract question for some "remove the audio" wordings.
- Its clarification questions are long and suggest MiniCut phrasings ('For example: "keep only START to END seconds of clip.mp4"').

## Intended use

Simple single edits of local video files that you can check afterwards: keep or remove a time range, join clips in order, resize, change speed, re-encode, extract audio, mute. Name the file and give times in seconds.

**Out of scope:**
- relative edits ("a bit shorter", "the last part");
- multi-step edits;
- anything where a wrong cut is costly before you look at it;
- use without MiniCut's validation and verification;
- general chat or Q&A.

## Training

- **Base:** `openbmb/MiniCPM5-2B` at revision `42433e90dad95123ab87729fd7011e7110629556` (Apache-2.0), trained in BF16.
- **Method:** LoRA with rank 16, alpha 32, dropout 0.05.
  - Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
  - lr 1e-4, microbatch 2 × accumulation 2, max length 1024.
  - 100 optimizer steps at seed 1: 112 s on one RTX 3090, final train loss 0.049.
  - Each training row is rendered with the same system prompt and 8 few-shot turns used at inference. The loss covers only the assistant's JSON reply, and thinking is off in the chat template at training and inference.
  - Converted with llama.cpp `convert_lora_to_gguf.py` (`01818e495`).
- **Data:** `training/train_verified_v3_repaired.jsonl` (2,319 single-turn requests, SHA-256 `f53eeede…`).
  - Every label is generated from a sampled intent through a reviewed template table. The label comes only from MiniCut's Verus-verified core (`crates/minicut-core`): for each source instant, it proves whether that instant survives exactly as the request says.
  - Clips are synthetic (generated by `factory/`). No user data.
  - The mix is 2,022 tool calls and 297 clarifications.
  - 13 rows were relabelled before training ("cut the first N seconds of X" is a removal, not a question). The change is documented in `docs/release/v1/` with a per-row witness from the verified core.
- Recipes, generators, gates, both benchmarks and every result file are in the [GitHub repo](https://github.com/4-R-C-4-N-4/minicut) (`training/`, `eval/`, `docs/release/v1/`).

## Safety

The guarantees come from MiniCut, not from the model:
- the model never chooses file paths or output names;
- every call is validated against `ffprobe` before running, and impossible, malformed or no-op edits are rejected;
- `ffmpeg` runs from a fixed argument list with no shell;
- each render is verified before it is published under a new, unused name;
- source files are never render targets.

## License and attribution

Adapter weights: Apache-2.0, as a derivative of MiniCPM5-2B by OpenBMB (Apache-2.0). MiniCut's code is Apache-2.0.
