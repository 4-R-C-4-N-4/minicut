# MiniCut

A local video editor driven by a small language model. Type the edit in plain English. MiniCut writes one new, verified video file, and your source files are never modified.

```
$ minicut "remove 5 to 12 seconds" clip.mp4
done: remove 5.0-12.0s from clip.mp4 and keep the other 23.0s
wrote /home/me/videos/clip_cut_out.mp4
verified: cut_out ok: duration 23.00s
sources were not modified
```

How it works: a fine-tuned [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) running in llama.cpp turns your request into one JSON tool call, constrained by a GBNF grammar. MiniCut then:
1. checks the call against `ffprobe`;
2. builds a fixed `ffmpeg` command (no shell) and runs it;
3. verifies the output;
4. publishes it under a new name.

The model never chooses file paths. Model: [4rc4n4/minicut-minicpm5-2b-GGUF](https://huggingface.co/4rc4n4/minicut-minicpm5-2b-GGUF).

Tools: `trim` (keep a range), `cut_out` (remove a range), `concat`, `scale`, `speed`, `convert`, `extract_audio`, `mute`, plus `clarify` when the request is missing something.

## Requirements

- Linux (tested) with Python ≥ 3.11
- `ffmpeg` and `ffprobe` on `PATH`
- [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, on `PATH` or passed with `--llama-server`. GPU recommended; `--cpu` works.
- About 1.6 GB of disk for the model files. Outputs need a filesystem with hard links.

## Install and set up

```bash
uv tool install git+https://github.com/4-R-C-4-N-4/minicut@v1.0.0   # or: pipx install git+...@v1.0.0
minicut setup     # downloads the base model and the MiniCut adapter, checks both SHA-256 pins
minicut serve     # runs llama-server with the evaluated settings; leave it running
```

`minicut setup` downloads two files into `~/.local/share/minicut/models/` and writes `~/.config/minicut/config.json`:
- the stock MiniCPM5-2B Q4_K_M from `openbmb/MiniCPM5-2B-GGUF`, at a pinned revision;
- the 100 MB MiniCut LoRA adapter.

A file whose hash does not match is never used. Options:
- `--llama-server PATH`
- `--cpu`
- `--port N` (default 18090)
- `--base FILE` / `--adapter FILE` to use local copies
- `--stock` to serve the base model without the adapter

## Try it

```bash
minicut demo ~/minicut-demo      # writes a 30-second practice clip
cd ~/minicut-demo
minicut "keep only 5 to 12 seconds of clip.mp4" clip.mp4     # new 7 s file
minicut "remove 5 to 12 seconds from clip.mp4" clip.mp4      # new 23 s file
minicut "make clip.mp4 twice as fast" clip.mp4               # new 15 s file
minicut "mute clip.mp4" clip.mp4                             # same picture, no audio
minicut "trim clip.mp4" clip.mp4                             # asks which seconds
```

More:

```bash
minicut "keep only 5 to 12 seconds" clip.mp4 --preview       # show the plan, write nothing
minicut "join a.mp4 and then b.mp4" a.mp4 b.mp4 --output-dir renders/
minicut --help                                               # how to phrase requests
```

- **Exit codes:** 0 done or previewed, 1 rejected or failed, 2 usage/model/file error, 3 the model asked a question.
- **Scripting:** `--json` prints machine-readable output.
- **Another server:** `--llm-url URL` or `MINICUT_LLM_URL`.

## What to expect

**Read the `done:` line.** It states the edit that actually ran. Verification proves the file matches that plan, not that the model understood you. If you're unsure, use `--preview` first.

On MiniCut's 38-case release benchmark, the 1.0 model passed 34/38, against 25/38 for the stock model. On the 200 development requests it scored 189/200, against 167/200 for stock. In one release case it did the opposite edit: "take 4 to 11 seconds out of" kept that range instead of removing it. To remove a part, say "remove", "delete", "cut … out" or "cut … off". The 1.0 model reads "snip …" and "take … out of …" as *keep*, and asks a question about less common wordings ("X without seconds 2 to 8", "I don't want seconds 1 to 5"). `minicut --help` lists this under the phrasebook. Full results and caveats are on the [model card](https://huggingface.co/4rc4n4/minicut-minicpm5-2b-GGUF).

Out of scope: relative edits ("a bit shorter"), multi-step edits, and general chat.

## Safety model

- Source files are never render targets and are never modified or deleted.
- The model never chooses file paths. You name the inputs, and outputs get a new, unused name.
- Every call is validated against `ffprobe` first. Impossible ranges, malformed arguments and edits that would change nothing are rejected.
- `ffmpeg` runs from a fixed argument list, never through a shell.
- Each render is verified before it is published. Failed renders publish nothing.

## Troubleshooting

- `cannot reach llama.cpp server`: start `minicut serve` (after `minicut setup`). If you run llama-server yourself, pass `--llm-url`.
- `llama-server not found`: install llama.cpp and put `llama-server` on `PATH`, or run `minicut setup --llama-server /path/to/llama-server`.
- `download failed` or `does not match the pinned SHA-256`: rerun `minicut setup`. A partial or corrupt file is never used, and a good existing copy is reused without downloading again.
- An empty or non-JSON reply from your own server: thinking must be off. MiniCut sends `enable_thinking: false` and the grammar on every request; start llama-server with `--jinja`.

## Development

Factory, tests, evaluation, training and the Rust port: see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), [PROGRESS.md](PROGRESS.md) and [spec.md](spec.md).

## License

Apache-2.0. The model adapter is Apache-2.0, as a derivative of MiniCPM5-2B by OpenBMB.
