"""MiniCut bounded task-loss layer-ablation scorer (CPU-testable, no GPU/real weights needed to test).

Measures per-tool macro cross-entropy loss on assistant-only target tokens for a real
Llama-family checkpoint, with a set of decoder blocks "skipped" via a forward-hook
proxy that keeps RoPE / causal mask / position_ids exactly as in the full model
(skip is purely a layer-output passthrough, cache off). This is proven equivalent
(see test_scorer.py) to a *physically sliced* reference model that actually removes
the same blocks, because Llama's rotary embedding is a function of absolute sequence
position only, never of decoder-layer index — so identity-skipping layer i produces
bit-identical hidden states to a model that never had layer i at all, given the same
position_ids and attention_mask.

No network, no GPU, no gradients at eval time. FP32 or BF16 must be passed explicitly
(no silent default) via --dtype. Determinism: eval always runs with
torch.use_deterministic_algorithms(True), fixed seed, no dropout (model.eval()).

Candidates are appended durably (one JSON object per line) to --out; reruns resume by
skipping any candidate whose identity key (checkpoint hash + calibration sha + dtype +
layer set) already exists in --out.

This module intentionally never loads a GPU, downloads anything, or exports a model.
The only writes are inside the directory given by --out (parent directories must
already exist or will be created by this script, never outside the explicit --out path).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable

# --------------------------------------------------------------------------------------
# Verified, assistant-only row preparation — reuses the exact training contract.
# --------------------------------------------------------------------------------------


def load_prepare_rows():
    """Import training.train_lora.prepare_rows from the real minicut repo, if present.

    Falls back to a self-contained re-implementation (same contract: verified
    assistant-only labels, exact prefix check) when the repo is not on sys.path,
    so this scorer stays runnable standalone for CPU testing.
    """
    try:
        from training.train_lora import prepare_rows  # type: ignore
        return prepare_rows
    except ImportError:
        return _prepare_rows_fallback


TURN_END = "<|im_end|>"


def _completion_example_fallback(messages: list[dict], tok, max_len: int) -> dict:
    answer = messages[-1]["content"]
    if not isinstance(answer, str) or not answer.strip() or TURN_END in answer:
        raise ValueError("empty or invalid assistant target")
    kwargs = {"tokenize": False, "enable_thinking": False}
    prefix = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    complete = tok.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    target = answer + TURN_END
    if complete != prefix + target + "\n":
        raise ValueError("unexpected chat template or assistant boundary")
    prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    ids = tok(complete.removesuffix("\n"), add_special_tokens=False)["input_ids"]
    if not prefix_ids or ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("tokenized serving prompt is not an exact prefix")
    if len(ids) > max_len:
        raise ValueError(f"row has {len(ids)} tokens, exceeds max length {max_len}")
    suffix = ids[len(prefix_ids):]
    if not suffix or tok.decode(suffix, skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False) != target:
        raise ValueError("supervised tokens do not decode to answer and turn end")
    return {"input_ids": ids, "labels": [-100] * len(prefix_ids) + suffix, "tool": None}


def _prepare_rows_fallback(data: bytes, tok, max_len: int) -> list[dict]:
    rows = []
    for line_no, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            system, user, assistant = json.loads(line)["messages"]
            if (system.get("role"), user.get("role"), assistant.get("role")) != (
                "system", "user", "assistant",
            ):
                raise ValueError("row does not follow the chat contract")
            call = json.loads(assistant["content"])
            if not isinstance(call, dict) or not isinstance(call.get("tool"), str):
                raise ValueError("assistant target must be a JSON tool call")
            row = _completion_example_fallback([system, user, assistant], tok, max_len)
            row["tool"] = call["tool"]
            rows.append(row)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"row {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("no calibration rows")
    return rows


def attach_tool_labels(rows: list[dict], data: bytes) -> None:
    """Best-effort: tag every row with its ground-truth tool name for macro grouping.

    If training.train_lora.prepare_rows is used (it does not carry "tool" through),
    we recover it independently from the same raw jsonl by re-reading the assistant
    JSON per non-blank line, 1:1 positional with the rows prepare_rows returned
    (prepare_rows raises on any bad row rather than skipping, so positions line up).
    """
    if rows and rows[0].get("tool") is not None:
        return
    lines = [l for l in data.decode("utf-8").splitlines() if l.strip()]
    if len(lines) != len(rows):
        raise ValueError("row count does not match calibration line count; cannot attach tools")
    for row, line in zip(rows, lines):
        assistant = json.loads(line)["messages"][-1]["content"]
        call = json.loads(assistant)
        row["tool"] = call.get("tool", "<unknown>")


# --------------------------------------------------------------------------------------
# Layer-skip proxy: forward-hook based, cache off, RoPE/position_ids untouched.
# --------------------------------------------------------------------------------------


class LayerSkipper:
    """Context manager that makes model.model.layers[i] a passthrough for i in skip_set.

    Implementation: monkey-patches the .forward of each skipped LlamaDecoderLayer to
    return its hidden_states input unchanged (plus None for attentions/present_kv),
    then restores the original forward on exit. Does not touch position_ids,
    position_embeddings (RoPE cos/sin), attention_mask, or any other layer, so the
    non-skipped layers see exactly the same inputs they would in the full model.
    use_cache must be False (enforced by the caller) so the passthrough contract
    (identity tuple) stays correct on every transformers version this targets.
    """

    def __init__(self, model, skip_set: frozenset[int]):
        self.layers = model.model.layers
        self.skip_set = skip_set
        self._originals: dict[int, object] = {}

    @staticmethod
    def _passthrough_forward(hidden_states, *args, **kwargs):
        """Identity passthrough. Current transformers LlamaDecoderLayer.forward returns
        a bare hidden_states tensor (no tuple wrapping); this matches that contract
        exactly so downstream layers/norm receive the identical type they expect.
        """
        return hidden_states

    def __enter__(self):
        for i in self.skip_set:
            layer = self.layers[i]
            self._originals[i] = layer.forward
            layer.forward = self._passthrough_forward
        return self

    def __exit__(self, *exc):
        for i, fwd in self._originals.items():
            self.layers[i].forward = fwd
        self._originals.clear()
        return False


def slice_model_physically(model_cls, config, state_dict_subset_fn, skip_set: frozenset[int]):
    """Build a reference model with the skipped decoder layers physically removed.

    Only used by the equivalence test (tiny synthetic model), never by the CLI scoring
    path — kept here so the test and the scorer share one definition of "skip" and
    cannot silently drift apart.
    """
    import copy

    kept = [i for i in range(config.num_hidden_layers) if i not in skip_set]
    sliced_config = copy.deepcopy(config)
    sliced_config.num_hidden_layers = len(kept)
    sliced = model_cls(sliced_config)
    state_dict_subset_fn(sliced, kept)
    return sliced


# --------------------------------------------------------------------------------------
# Loss computation: per-row and per-tool target-token CE, no grad, deterministic.
# --------------------------------------------------------------------------------------


def per_row_token_ce(logits, labels) -> tuple[float, int]:
    """Mean CE over target tokens (labels != -100) for a single unbatched row.

    Returns (mean_ce, n_target_tokens). Shapes: logits [T, V], labels [T].
    Standard next-token shift: logits[t] predicts labels[t+1] is NOT what we want here
    because labels are already aligned 1:1 with input_ids at the SAME position produced
    by a causal LM (labels[t] is the token input_ids[t] itself, masked with -100 on the
    prompt) — so the loss uses the conventional shift: logits[:-1] predict labels[1:].
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:-1, :]
    shift_labels = labels[1:]
    mask = shift_labels != -100
    n = int(mask.sum().item())
    if n == 0:
        return float("nan"), 0
    loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
    return float(loss.item()), n


def tool_decision_span(row: dict, tok) -> tuple[int, int] | None:
    """Best-effort token span (start, end) within the shifted-label index space that
    covers just the `"tool": "<name>"` decision, if (and only if) that span can be
    located unambiguously by exact-prefix decode matching — the same safety contract
    training/train_lora.py uses for the full-answer boundary. Returns None (never a
    guess) when the tokenizer's merge boundaries make this ambiguous for this row.
    """
    labels = row["labels"]
    tool = row.get("tool")
    if not tool:
        return None
    target_ids = [t for t in labels if t != -100]
    if not target_ids:
        return None
    needle = f'"tool": "{tool}"'
    full_text = tok.decode(target_ids, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
    char_pos = full_text.find(needle)
    if char_pos < 0:
        return None
    # Re-tokenize the exact prefix up to and including the needle and check the
    # resulting token count re-decodes to the same prefix text (prefix-safety check).
    prefix_text = full_text[: char_pos + len(needle)]
    for i in range(1, len(target_ids) + 1):
        candidate = tok.decode(target_ids[:i], skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
        if candidate == prefix_text:
            end = i
            break
    else:
        return None
    # start: first index whose decoded prefix already contains the opening of needle's
    # value; approximate conservatively by scanning backward one token at a time.
    start = end
    target_text = f'"{tool}"'
    for j in range(end, -1, -1):
        decoded_from_j = tok.decode(target_ids[j:end], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
        if target_text in decoded_from_j:
            start = j
        else:
            break
    # Map target_ids-local indices to the full labels-index space used by per_row_token_ce
    # (which operates after an -100 filter identical to target_ids construction order).
    return start, end


def score_candidate(model, rows: list[dict], tok, device, use_tool_decision: bool):
    import torch

    model.eval()
    per_row = []
    per_tool_losses: dict[str, list[float]] = {}
    per_tool_decision_losses: dict[str, list[float]] = {}
    decision_rows_covered = 0
    with torch.no_grad():
        for row in rows:
            input_ids = torch.tensor([row["input_ids"]], device=device)
            labels = torch.tensor(row["labels"], device=device)
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                        use_cache=False)
            logits = out.logits[0].float()
            ce, n = per_row_token_ce(logits, labels)
            per_row.append({"tool": row["tool"], "ce": ce, "n_tokens": n})
            per_tool_losses.setdefault(row["tool"], []).append(ce)

            if use_tool_decision:
                span = tool_decision_span(row, tok)
                if span is not None:
                    decision_rows_covered += 1
                    # target_ids-local span -> compute CE restricted to that slice of the
                    # already -100-filtered target sequence, re-using the same shifted
                    # logits/labels alignment as per_row_token_ce.
                    target_positions = [i for i, l in enumerate(row["labels"]) if l != -100]
                    abs_start = target_positions[span[0]] if span[0] < len(target_positions) else None
                    abs_end = target_positions[span[1] - 1] + 1 if span[1] - 1 < len(target_positions) else None
                    if abs_start is not None and abs_end is not None and abs_end > abs_start:
                        sub_labels = labels.clone()
                        keep = torch.zeros_like(sub_labels, dtype=torch.bool)
                        keep[abs_start:abs_end] = True
                        sub_labels[~keep] = -100
                        d_ce, d_n = per_row_token_ce(logits, sub_labels)
                        if d_n > 0:
                            per_tool_decision_losses.setdefault(row["tool"], []).append(d_ce)

    tools = sorted(per_tool_losses)
    macro_ce = sum(sum(v) / len(v) for v in per_tool_losses.values()) / len(per_tool_losses)
    micro_ce = sum(r["ce"] * r["n_tokens"] for r in per_row) / sum(r["n_tokens"] for r in per_row)
    result = {
        "macro_ce": macro_ce,
        "micro_ce": micro_ce,
        "per_tool_ce": {t: sum(v) / len(v) for t, v in per_tool_losses.items()},
        "per_row": per_row,
        "n_rows": len(rows),
        "n_tools": len(tools),
    }
    if use_tool_decision:
        coverage = decision_rows_covered / len(rows) if rows else 0.0
        result["tool_decision_coverage"] = coverage
        if per_tool_decision_losses:
            result["tool_decision_macro_ce"] = (
                sum(sum(v) / len(v) for v in per_tool_decision_losses.values())
                / len(per_tool_decision_losses)
            )
            result["tool_decision_per_tool_ce"] = {
                t: sum(v) / len(v) for t, v in per_tool_decision_losses.items()
            }
        else:
            result["tool_decision_macro_ce"] = None
    return result


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _sha256_dir_manifest(path: Path) -> str:
    """Hash parity manifest for a local HF snapshot dir: sha256 of (relative path,
    file sha256) pairs sorted by path, so any file change anywhere in the checkpoint
    changes this hash. Never touches the network; only reads local files already
    present under --base.
    """
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        rel = f.relative_to(path).as_posix()
        h.update(rel.encode())
        h.update(_sha256_file(f).encode())
    return h.hexdigest()


def _parse_ablation_spec(spec: str) -> frozenset[int]:
    """'baseline' -> empty set; '5' -> {5}; '3,4,5' -> {3,4,5} (joint ablation)."""
    spec = spec.strip()
    if spec == "baseline":
        return frozenset()
    return frozenset(int(x) for x in spec.split(",") if x.strip())


def candidate_key(checkpoint_hash: str, calib_sha: str, dtype: str, layers: frozenset[int]) -> str:
    payload = json.dumps({
        "checkpoint_hash": checkpoint_hash, "calib_sha": calib_sha, "dtype": dtype,
        "layers": sorted(layers),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def load_done_keys(out_path: Path) -> set[str]:
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["candidate_key"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path,
                     help="Local HF snapshot directory (one real checkpoint instance)")
    ap.add_argument("--calibration", required=True, type=Path,
                     help="jsonl calibration file, same chat contract as training data")
    ap.add_argument("--calibration-sha256", required=True,
                     help="Explicit expected sha256 of --calibration; mismatch aborts")
    ap.add_argument("--dtype", required=True, choices=["fp32", "bf16"],
                     help="No default: pin explicitly")
    ap.add_argument("--ablations", required=True, nargs="+",
                     help="One or more of: baseline, 'LAYER', or 'L1,L2,...' for joint masks")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-rows", type=int, help="Bound calibration set for CPU smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tool-decision", action="store_true",
                     help="Also report the isolated tool-name-decision CE, where separable")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = ap.parse_args(list(argv) if argv is not None else None)

    import torch
    if args.device == 'cuda':
        if (os.environ.get('CUDA_VISIBLE_DEVICES') != 'GPU-e82e59ae-aba4-1fff-25a6-211616234334'
            or torch.cuda.device_count() != 1 or 'RTX 4070' not in torch.cuda.get_device_name(0)
            or not torch.cuda.is_bf16_supported()):
            raise RuntimeError('expected only the BF16-capable RTX 4070')
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)

    calib_bytes = args.calibration.read_bytes()
    actual_sha = hashlib.sha256(calib_bytes).hexdigest()
    if actual_sha != args.calibration_sha256:
        raise SystemExit(f"calibration sha256 mismatch: expected {args.calibration_sha256}, "
                          f"got {actual_sha}")

    if not args.base.is_dir():
        raise SystemExit("--base must be a local HF snapshot directory")
    checkpoint_hash = _sha256_dir_manifest(args.base)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    prepare_rows = load_prepare_rows()
    rows = prepare_rows(calib_bytes, tok, args.max_len)
    attach_tool_labels(rows, calib_bytes)
    if args.max_rows:
        rows = rows[: args.max_rows]

    torch_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model, loading = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch_dtype, local_files_only=True, trust_remote_code=False,
        output_loading_info=True, device_map={"": args.device},
    )
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError(f'checkpoint did not load exactly: {loading}')
    model.config.use_cache = False
    model.eval()

    done = load_done_keys(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for spec in args.ablations:
        layers = _parse_ablation_spec(spec)
        run_config = json.dumps([args.dtype, args.max_len, args.max_rows, args.seed, args.tool_decision,
                                 _sha256_file(Path(__file__)), torch.__version__, args.device])
        key = candidate_key(checkpoint_hash, actual_sha, run_config, layers)
        if key in done:
            print(f"skip (resumed): {spec}", file=sys.stderr)
            continue
        with LayerSkipper(model, layers):
            metrics = score_candidate(model, rows, tok, model.device, args.tool_decision)
        record = {
            "candidate_key": key,
            "ablation_spec": spec,
            "ablated_layers": sorted(layers),
            "checkpoint_hash": checkpoint_hash,
            "base": str(args.base),
            "calibration_sha256": actual_sha,
            "dtype": args.dtype,
            "device": args.device,
            "n_rows": len(rows),
            **metrics,
        }
        if args.device == 'cuda':
            record['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        if not all(math.isfinite(r['ce']) for r in metrics['per_row']):
            raise RuntimeError(f'nonfinite loss for {spec}')
        with args.out.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        print(f"done: {spec} macro_ce={metrics['macro_ce']:.4f}")


if __name__ == "__main__":
    main()
