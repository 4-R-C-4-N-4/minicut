"""MiniCut adjacent-pair activation capture + local fitting (CPU/CUDA toy-safe core).

Contract (scoped to this toy build):
  - Freeze a teacher model. For a set of non-overlapping adjacent layer-index
    pairs (lo, hi=lo+1), capture the *actual* forward arguments the teacher's
    decoder layer at `lo` receives (hidden_states, attention_mask,
    position_ids, position_embeddings=(cos,sin), use_cache) and the real
    output of layer `hi` given that input run through lo then hi.
  - Train only a deepcopy of the successor block (index `hi`) per pair to
    reproduce that pair's output from that pair's captured input, with a
    masked, normalized, FP32 reconstruction loss.
  - No gradients ever reach the teacher. No GPU duplication of the whole
    teacher during backprop (we evict non-pair teacher layers from the
    autograd path by capturing with torch.no_grad and only materializing the
    tiny successor block for backprop).
  - Stop after exactly `--updates` total optimizer steps across all pairs
    combined (round-robin), never fitting on the independent check split.
  - Output safetensors with keys `model.layers.{ORIGINAL_INDEX}.<substate>`
    using the pair's *successor* original index, plus a JSON metrics +
    provenance sidecar.

This module intentionally has no network/install/device-enumeration side
effects beyond what --device requests, and never touches real repo weights.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file


# --------------------------------------------------------------------------- #
# Provenance / dataset loading
# --------------------------------------------------------------------------- #

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} hash mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


@dataclass
class ToyRow:
    """A minimal, tokenizer-free training example: pre-tokenized ids + a
    causal-valid attention mask. Real deployment rows come from
    training.train_lora.prepare_rows (chat-template tokenized); toy/synthetic
    rows used in CPU tests follow this same {input_ids, attention_mask} shape
    so the capture/fit core is identical in both paths."""

    input_ids: list[int]
    attention_mask: list[int]


def load_jsonl_rows(path: Path, max_len: int) -> list[ToyRow]:
    """Parse a bounded-sample toy/check jsonl of {"input_ids": [...]} rows
    (optionally {"attention_mask": [...]}). Raises ValueError on any
    malformed row — never silently drops or fabricates data."""
    rows: list[ToyRow] = []
    raw = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"row {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict) or "input_ids" not in obj:
            raise ValueError(f"row {line_no}: missing 'input_ids'")
        ids = obj["input_ids"]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
            raise ValueError(f"row {line_no}: 'input_ids' must be a non-empty list[int]")
        if len(ids) > max_len:
            raise ValueError(f"row {line_no}: input_ids longer than max_len={max_len}")
        mask = obj.get("attention_mask", [1] * len(ids))
        if not isinstance(mask, list) or len(mask) != len(ids) or not all(m in (0, 1) for m in mask):
            raise ValueError(f"row {line_no}: 'attention_mask' must match input_ids length, values 0/1")
        causal_len = sum(1 for m in mask if m == 1)
        if causal_len <= 0:
            raise ValueError(f"row {line_no}: attention_mask has no valid (positive) causal length")
        rows.append(ToyRow(input_ids=ids, attention_mask=mask))
    if not rows:
        raise ValueError(f"{path}: no usable rows")
    return rows


def collate(rows: list[ToyRow], pad_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    maxlen = max(len(r.input_ids) for r in rows)
    ids, attn = [], []
    for r in rows:
        pad = maxlen - len(r.input_ids)
        ids.append(r.input_ids + [pad_id] * pad)
        attn.append(r.attention_mask + [0] * pad)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attn, dtype=torch.long, device=device),
    }


# --------------------------------------------------------------------------- #
# Non-overlapping pair validation
# --------------------------------------------------------------------------- #

def validate_pairs(pairs: list[tuple[int, int]], num_layers: int) -> None:
    seen: set[int] = set()
    for lo, hi in pairs:
        if hi != lo + 1:
            raise ValueError(f"pair ({lo},{hi}) is not adjacent")
        if lo < 0 or hi >= num_layers:
            raise ValueError(f"pair ({lo},{hi}) out of range for {num_layers} layers")
        if lo in seen or hi in seen:
            raise ValueError(f"pair ({lo},{hi}) overlaps another requested pair")
        seen.add(lo)
        seen.add(hi)


# --------------------------------------------------------------------------- #
# Capture: real forward args into each pair's entrance, real pair output
# --------------------------------------------------------------------------- #

@dataclass
class PairCapture:
    lo: int
    hi: int
    # Captured actual forward inputs to layer `lo` (teacher, no_grad):
    hidden_states: torch.Tensor
    attention_mask: torch.Tensor | None
    position_ids: torch.Tensor
    position_embeddings: tuple[torch.Tensor, torch.Tensor]
    # Real teacher output after running hidden_states through lo then hi:
    target_hidden_states: torch.Tensor
    # Row-level validity mask (batch, seq) for masked loss normalization:
    valid_mask: torch.Tensor


def _rotary_and_causal_mask(model, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    """Precompute RoPE cos/sin and the causal mask exactly as the model does
    internally, so captured args are the real ones, not re-derived guesses."""
    device = input_ids.device
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(input_ids.shape[0], -1)
    inputs_embeds = model.model.embed_tokens(input_ids)
    position_embeddings = model.model.rotary_emb(inputs_embeds, position_ids)
    # Standard additive causal mask combined with padding, matches HF's
    # _update_causal_mask semantics (bool->float -inf) at FP32 for stability.
    causal = torch.full((seq_len, seq_len), float("-inf"), device=device)
    causal = torch.triu(causal, diagonal=1)
    pad = (1.0 - attention_mask[:, None, None, :].to(torch.float32)) * float("-inf")
    pad = torch.nan_to_num(pad, nan=0.0)
    mask4d = causal[None, None, :, :] + pad
    mask4d = torch.nan_to_num(mask4d, nan=float("-inf"))
    return inputs_embeds, position_ids, position_embeddings, mask4d


@torch.no_grad()
def capture_pairs(
    model,
    pairs: list[tuple[int, int]],
    batch: dict[str, torch.Tensor],
) -> list[PairCapture]:
    """Single frozen forward pass through the teacher, capturing the real
    entrance args + real output for every requested non-overlapping pair."""
    model.eval()
    input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
    hidden, position_ids, position_embeddings, mask4d = _rotary_and_causal_mask(
        model, input_ids, attention_mask
    )
    layers = model.model.layers
    want_lo = {lo: hi for lo, hi in pairs}
    want_hi = {hi: lo for lo, hi in pairs}
    valid_mask = attention_mask.to(torch.float32)
    pending: dict[int, dict[str, Any]] = {}
    results: list[PairCapture] = []
    for idx, layer in enumerate(layers):
        if idx in want_lo:
            pending[idx] = {
                "hidden_states": hidden.clone(),
                "attention_mask": mask4d.clone(),
                "position_ids": position_ids.clone(),
                "position_embeddings": (position_embeddings[0].clone(), position_embeddings[1].clone()),
            }
        out = layer(
            hidden,
            attention_mask=mask4d,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
        hidden = out[0] if isinstance(out, tuple) else out
        if idx in want_hi:
            lo = want_hi[idx]
            entrance = pending.pop(lo)
            results.append(
                PairCapture(
                    lo=lo,
                    hi=idx,
                    hidden_states=entrance["hidden_states"],
                    attention_mask=entrance["attention_mask"],
                    position_ids=entrance["position_ids"],
                    position_embeddings=entrance["position_embeddings"],
                    target_hidden_states=hidden.clone(),
                    valid_mask=valid_mask.clone(),
                )
            )
    results.sort(key=lambda c: c.lo)
    return results


# --------------------------------------------------------------------------- #
# Local reconstruction loss + training
# --------------------------------------------------------------------------- #

def masked_normalized_fp32_error(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Masked, FP32, per-element-normalized reconstruction error.

    Normalizes by the target's own FP32 variance so the loss is scale-free
    across pairs/layers, and masks out padded positions before averaging.
    """
    pred32 = pred.to(torch.float32)
    tgt32 = target.to(torch.float32)
    mask = valid_mask.to(torch.float32)
    if mask.sum() <= 0:
        raise ValueError("masked_normalized_fp32_error: no valid (unmasked) positions")
    mask_e = mask.unsqueeze(-1)
    sq_err = (pred32 - tgt32).pow(2) * mask_e
    denom_elems = mask_e.sum() * pred32.shape[-1]
    mse = sq_err.sum() / denom_elems
    tgt_var = (tgt32.pow(2) * mask_e).sum() / denom_elems
    tgt_var = torch.clamp(tgt_var, min=1e-8)
    return mse / tgt_var


@dataclass
class PairTrainState:
    lo: int
    hi: int
    block: torch.nn.Module
    optimizer: torch.optim.Optimizer


def build_pair_states(model, pairs: list[tuple[int, int]], device: torch.device, lr: float) -> dict[int, PairTrainState]:
    """Deepcopy each successor block (`hi`) as a standalone trainable module.
    No reference to the teacher is kept inside the copy; the teacher's
    parameters are never touched and never receive gradients."""
    states: dict[int, PairTrainState] = {}
    for lo, hi in pairs:
        block = copy.deepcopy(model.model.layers[hi]).to(device)
        block.train()
        for p in block.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(block.parameters(), lr=lr)
        states[hi] = PairTrainState(lo=lo, hi=hi, block=block, optimizer=opt)
    return states


def run_pair_forward(block: torch.nn.Module, cap: PairCapture) -> torch.Tensor:
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cap.hidden_states.is_cuda):
        out = block(
            cap.hidden_states,
            attention_mask=cap.attention_mask,
            position_ids=cap.position_ids,
            position_embeddings=cap.position_embeddings,
        )
    return out[0] if isinstance(out, tuple) else out


def train_blocks(
    model,
    pairs: list[tuple[int, int]],
    train_rows: list[ToyRow],
    total_updates: int,
    device: torch.device,
    pad_id: int,
    lr: float = 1e-3,
    batch_size: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Round-robin train each pair's successor block for `total_updates`
    optimizer steps SPLIT ACROSS ALL PAIRS (never per-pair), using only the
    frozen teacher's captured pair activations. Returns metrics."""
    if total_updates <= 0:
        raise ValueError("total_updates must be positive")
    validate_pairs(pairs, len(model.model.layers))
    g = torch.Generator().manual_seed(seed)
    states = build_pair_states(model, pairs, device, lr)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    loss_history: dict[int, list[float]] = {hi: [] for hi in states}
    order = list(states.keys())
    step = 0
    n_rows = len(train_rows)
    while step < total_updates:
        hi = order[step % len(order)]
        st = states[hi]
        idxs = torch.randint(0, n_rows, (min(batch_size, n_rows),), generator=g).tolist()
        batch_rows = [train_rows[i] for i in idxs]
        batch = collate(batch_rows, pad_id, device)
        caps = capture_pairs(model, [(st.lo, st.hi)], batch)
        cap = caps[0]
        pred = run_pair_forward(st.block, cap)
        loss = masked_normalized_fp32_error(pred, cap.target_hidden_states, cap.valid_mask)
        if not torch.isfinite(loss):
            raise RuntimeError(f'nonfinite fit loss for layer {hi}')
        st.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        st.optimizer.step()
        loss_history[hi].append(float(loss.detach().cpu()))
        step += 1

    metrics: dict[str, Any] = {"updates_total": step, "per_pair": {}}
    for hi, st in states.items():
        hist = loss_history[hi]
        metrics["per_pair"][str(hi)] = {
            "lo": st.lo,
            "hi": st.hi,
            "updates": len(hist),
            "first_loss": hist[0] if hist else None,
            "last_loss": hist[-1] if hist else None,
            "loss_history": hist,
        }
    return {"states": states, "metrics": metrics}


@torch.no_grad()
def evaluate_local_fit(model, pairs: list[tuple[int, int]], states: dict[int, PairTrainState], rows: list[ToyRow], device: torch.device, pad_id: int) -> dict[str, float]:
    """Masked normalized FP32 error on a held split, never used for fitting."""
    batch = collate(rows, pad_id, device)
    caps = capture_pairs(model, pairs, batch)
    out = {}
    for cap in caps:
        st = states[cap.hi]
        st.block.eval()
        pred = run_pair_forward(st.block, cap)
        err = masked_normalized_fp32_error(pred, cap.target_hidden_states, cap.valid_mask)
        out[str(cap.hi)] = float(err.detach().cpu())
    return out


# --------------------------------------------------------------------------- #
# Output: safetensors with original-index keys + JSON provenance
# --------------------------------------------------------------------------- #

def save_trained_blocks(states: dict[int, PairTrainState], out_path: Path) -> dict[str, list[str]]:
    tensors: dict[str, torch.Tensor] = {}
    keys_by_block: dict[str, list[str]] = {}
    for hi, st in states.items():
        sd = st.block.state_dict()
        block_keys = []
        for k, v in sd.items():
            full_key = f"model.layers.{hi}.{k}"
            tensors[full_key] = v.detach().to(torch.float32).contiguous().cpu()
            block_keys.append(full_key)
        keys_by_block[str(hi)] = sorted(block_keys)
    save_file(tensors, str(out_path))
    return keys_by_block


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_pairs(spec: str) -> list[tuple[int, int]]:
    """'16-17,37-38' -> [(16,17),(37,38)]"""
    pairs = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        a, b = chunk.split("-")
        pairs.append((int(a), int(b)))
    if not pairs:
        raise ValueError("--pairs produced no pairs")
    return pairs


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name.startswith("cuda"):
        if ":" in name:
            uuid_or_idx = name.split(":", 1)[1]
            if "-" in uuid_or_idx:  # looks like a GPU UUID, not an index
                raise ValueError(
                    "device UUID selection must be done via CUDA_VISIBLE_DEVICES=<uuid> "
                    "with --device cuda:0; this CLI never enumerates or binds GPUs implicitly"
                )
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device {name} requested but CUDA is not available")
        return torch.device(name)
    raise ValueError(f"unsupported --device {name!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="MiniCut adjacent-pair activation capture + local fitting"
    )
    ap.add_argument("--base", type=Path, required=True, help="path to frozen base/teacher checkpoint dir")
    ap.add_argument("--train", type=Path, required=True, help="training-only jsonl corpus")
    ap.add_argument("--train-sha256", type=str, required=True, help="expected sha256 of --train")
    ap.add_argument("--check", type=Path, required=True, help="diagnostic-only jsonl (never fit on)")
    ap.add_argument("--check-sha256", type=str, required=True, help="expected sha256 of --check")
    ap.add_argument("--out", type=Path, required=True, help="output .safetensors path")
    ap.add_argument("--updates", type=int, required=True, help="total optimizer updates across all pairs")
    ap.add_argument("--device", type=str, default="cpu", help="cpu or cuda:<index> (bind GPUs via CUDA_VISIBLE_DEVICES=<uuid>)")
    ap.add_argument("--pairs", type=str, default="16-17,37-38", help="comma list of lo-hi adjacent pairs")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-rows", type=int, default=0, help="if >0, cap rows read from --train for a bounded run")
    return ap


def run_cli(argv: list[str], model_loader) -> dict[str, Any]:
    """model_loader(base_path, device) -> (model, pad_id, num_layers, tokenize_fn_or_None)
    is injected so tests can hand in a tiny toy model with no real weights."""
    args = build_arg_parser().parse_args(argv)
    torch.manual_seed(args.seed)

    verify_hash(args.train, args.train_sha256, "--train")
    verify_hash(args.check, args.check_sha256, "--check")

    device = resolve_device(args.device)
    model, pad_id, num_layers = model_loader(args.base, device)
    pairs = parse_pairs(args.pairs)
    validate_pairs(pairs, num_layers)

    train_rows = load_jsonl_rows(args.train, args.max_len)
    check_rows = load_jsonl_rows(args.check, args.max_len)
    if args.sample_rows > 0:
        train_rows = train_rows[: args.sample_rows]

    result = train_blocks(
        model, pairs, train_rows, args.updates, device, pad_id,
        lr=args.lr, batch_size=args.batch_size, seed=args.seed,
    )
    states = result["states"]
    check_fit = evaluate_local_fit(model, pairs, states, check_rows, device, pad_id)

    keys_by_block = save_trained_blocks(states, args.out)

    provenance = {
        "base": str(args.base),
        "train_path": str(args.train),
        "train_sha256": args.train_sha256,
        "check_path": str(args.check),
        "check_sha256": args.check_sha256,
        "pairs": pairs,
        "updates_requested": args.updates,
        "device": args.device,
        "seed": args.seed,
        "timestamp": time.time(),
        "keys_by_block": keys_by_block,
    }
    metrics = {
        "train": result["metrics"],
        "check_diagnostic_only_local_fit": check_fit,
        "provenance": provenance,
    }
    out_json = args.out.with_suffix(".metrics.json")
    out_json.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    raise SystemExit("import this module from a toy-model-injecting entrypoint; see tests")
