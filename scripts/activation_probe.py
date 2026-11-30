"""Read-only live-activation screen for the pinned 38-layer teacher.

No export, no training, no weight writes. Pure forward passes under
torch.no_grad(), measuring the effect of skipping whole transformer
blocks or just their attention / MLP sub-modules at specific layer
indices, during prompt prefill ("encode") and autoregressive decode
("decode") separately.

Media encode/decode (video/audio containers, ffmpeg) is a completely
different, unrelated concept from this module's "encode"/"decode" and
is never touched here -- this module only ever runs text-token
forward passes through an already-materialized HF causal LM.

Portable: works on any decoder-only causal LM exposing `model.model.layers`
(Llama family). No dependency on project-specific paths; callers pass in
an already-loaded model/tokenizer.
"""
from __future__ import annotations

import contextlib
import dataclasses
import time
from typing import Iterable, Literal

import torch

SkipMode = Literal["block", "attention", "mlp"]


@dataclasses.dataclass
class SkipSpec:
    layer_index: int
    mode: SkipMode


def _get_layers(model):
    # HF LlamaForCausalLM / most decoder-only causal LMs: model.model.layers
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError("model does not expose .model.layers (decoder stack)")
    return layers


@contextlib.contextmanager
def skip_layers(model, specs: Iterable[SkipSpec]):
    """Monkeypatch forward() of selected decoder layers for the duration
    of the `with` block, then always restore the originals -- read-only,
    no state is permanently mutated on the model."""
    specs = list(specs)
    layers = _get_layers(model)
    indices = [spec.layer_index for spec in specs]
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate layer in bypass mask")
    if any(not 0 <= idx < len(layers) for idx in indices):
        raise ValueError("layer index out of range in bypass mask")
    touched = []
    try:
        for spec in specs:
            layer = layers[spec.layer_index]
            had_override = "forward" in layer.__dict__
            touched.append((spec.layer_index, had_override, layer.__dict__.get("forward")))
            layer.forward = _make_skip_forward(layer, spec.mode)
        yield
    finally:
        for idx, had_override, prev in touched:
            layer = layers[idx]
            if had_override:
                layer.forward = prev
            else:
                layer.__dict__.pop("forward", None)


def _run_attention(layer, hidden_states, kwargs):
    """Call self_attn exactly as the stock LlamaDecoderLayer.forward does, so
    any KV cache passed in (DynamicCache etc.) still gets a real update for
    this layer -- required for cache-index consistency across later layers
    and later decode steps, independent of whether we keep or discard the
    attention branch's contribution to the residual stream."""
    normed = layer.input_layernorm(hidden_states)
    attn_out = layer.self_attn(
        hidden_states=normed,
        attention_mask=kwargs.get("attention_mask"),
        position_ids=kwargs.get("position_ids"),
        past_key_values=kwargs.get("past_key_values"),
        use_cache=kwargs.get("use_cache"),
        position_embeddings=kwargs.get("position_embeddings"),
        cache_position=kwargs.get("cache_position"),
    )
    attn_hidden = attn_out[0] if isinstance(attn_out, tuple) else attn_out
    return attn_hidden


def _make_skip_forward(layer, mode: SkipMode):
    def block_forward(hidden_states, **kwargs):
        # Whole block contributes nothing to the residual stream, but the
        # attention sub-call still runs so this layer's KV cache slot is
        # populated normally (required so later layers/decode steps keep
        # correct, aligned cache indices under a fixed mask).
        residual = hidden_states
        attn_hidden = _run_attention(layer, hidden_states, kwargs)
        hidden_states = residual + 0.0 * attn_hidden  # discard attn effect
        normed = layer.post_attention_layernorm(hidden_states)
        mlp_out = layer.mlp(normed)
        hidden_states = hidden_states + 0.0 * mlp_out  # discard mlp effect
        return hidden_states

    def attention_only_skip_forward(hidden_states, **kwargs):
        # Attention sub-layer contributes nothing; MLP branch runs normally.
        residual = hidden_states
        attn_hidden = _run_attention(layer, hidden_states, kwargs)
        hidden_states = residual + 0.0 * attn_hidden  # discard attn effect, keep cache update
        residual2 = hidden_states
        normed = layer.post_attention_layernorm(hidden_states)
        hidden_states = residual2 + layer.mlp(normed)
        return hidden_states

    def mlp_only_skip_forward(hidden_states, **kwargs):
        # Self-attention runs and contributes normally; MLP branch discarded.
        residual = hidden_states
        attn_hidden = _run_attention(layer, hidden_states, kwargs)
        hidden_states = residual + attn_hidden
        residual2 = hidden_states
        normed = layer.post_attention_layernorm(hidden_states)
        mlp_out = layer.mlp(normed)
        hidden_states = hidden_states + 0.0 * mlp_out  # discard mlp effect
        return hidden_states

    return {
        "block": block_forward,
        "attention": attention_only_skip_forward,
        "mlp": mlp_only_skip_forward,
    }[mode]


@torch.no_grad()
def encode_then_decode(model, input_ids, attention_mask, forced_decode_ids, specs=()):
    """Run prefill ("encode") and autoregressive decode separately with
    a SEPARATE cache per intervention and a mask that only ever grows by
    append (fixed prefix carried through both phases).

    `forced_decode_ids` is a (batch, n_decode_steps) LongTensor of the
    SAME teacher-forced continuation tokens used for every arm (baseline
    and every bypass). This is the paired-diagnostic requirement: without
    a forced continuation, a free-running argmax decode can diverge
    between arms after step 1, after which per-step logits are no longer
    comparing the same decision position and later "changes" are noise,
    not a measured effect of the bypass. Decode logits here are always
    "predict token t+1 given the true token history up to t", for every
    arm, so step i is the same decision across arms by construction.

    Returns per-phase metrics: logits, separately-timed wall-clock
    seconds for prefill vs decode, token counts for each phase, and the
    cache length measured at the correct point in time for each label
    (previously this repo's cache_len_after_encode was actually read
    after the whole decode loop -- a stale, mislabeled number). If a
    bypass leaves the cache in a shape/state the decode phase can't
    consume, the decode phase is reported as unmeasured rather than
    silently producing numbers from a broken cache.

    This is read-only inference: no gradients, no parameter updates,
    nothing written back to the model or to disk by this function.
    """
    from transformers import DynamicCache

    model.eval()
    cache = DynamicCache()
    cm = skip_layers(model, specs) if specs else contextlib.nullcontext()
    n_decode_steps = forced_decode_ids.shape[1] if forced_decode_ids is not None else 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_encode_0 = time.perf_counter()
    with cm:
        encode_out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
        )
        encode_logits = encode_out.logits[:, -1, :].clone()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_encode_1 = time.perf_counter()
        # Correct measurement point: right after prefill, before any decode step.
        cache_len_after_encode = cache.get_seq_length() if hasattr(cache, "get_seq_length") else None

        decode_logits = []
        decode_unmeasured = False
        decode_error = None
        cur_mask = attention_mask
        t_decode_0 = time.perf_counter()
        try:
            for step in range(n_decode_steps):
                # Teacher-forced: feed the SAME true-continuation token for
                # every arm, never this arm's own (possibly diverged) argmax.
                forced_token = forced_decode_ids[:, step : step + 1]
                cur_mask = torch.cat(
                    [cur_mask, cur_mask.new_ones((cur_mask.shape[0], 1))], dim=1
                )
                step_out = model(
                    input_ids=forced_token,
                    attention_mask=cur_mask,
                    past_key_values=cache,
                    use_cache=True,
                )
                step_logits = step_out.logits[:, -1, :].clone()
                decode_logits.append(step_logits)
        except Exception as exc:  # noqa: BLE001 -- deliberately broad: any
            # cache/shape break under a bypass must fail the decode phase
            # loudly as "unmeasured", not surface a partial/garbage result.
            decode_unmeasured = True
            decode_error = f"{type(exc).__name__}: {exc}"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_decode_1 = time.perf_counter()
        cache_len_after_decode = (
            cache.get_seq_length() if hasattr(cache, "get_seq_length") else None
        )

    n_encode_tokens = int(input_ids.shape[1])
    encode_seconds = t_encode_1 - t_encode_0
    decode_seconds = t_decode_1 - t_decode_0
    n_decode_measured = len(decode_logits)

    return {
        "encode_logits": encode_logits,
        "decode_logits": decode_logits,
        "decode_unmeasured": decode_unmeasured,
        "decode_error": decode_error,
        "cache_len_after_encode": cache_len_after_encode,
        "cache_len_after_decode": cache_len_after_decode,
        "phase_metrics": {
            "n_encode_tokens": n_encode_tokens,
            "encode_seconds": encode_seconds,
            "encode_tokens_per_second": (n_encode_tokens / encode_seconds) if encode_seconds > 0 else None,
            "n_decode_steps_requested": n_decode_steps,
            "n_decode_steps_measured": n_decode_measured,
            "decode_seconds": decode_seconds if n_decode_measured else None,
            "decode_tokens_per_second": (
                (n_decode_measured / decode_seconds) if decode_seconds > 0 and n_decode_measured else None
            ),
        },
    }


def margin(logits: torch.Tensor) -> torch.Tensor:
    """Top1-vs-top2 logit margin per row -- cheap tool/argument-choice
    sensitivity metric that doesn't require a full KL/divergence pass."""
    top2 = torch.topk(logits, k=2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def compare_margins(baseline_logits, skipped_logits):
    base_tok = baseline_logits.argmax(dim=-1)
    skip_tok = skipped_logits.argmax(dim=-1)
    return {
        "argmax_changed": bool((base_tok != skip_tok).any().item()),
        "baseline_margin": margin(baseline_logits).tolist(),
        "skipped_margin": margin(skipped_logits).tolist(),
        "baseline_argmax": base_tok.tolist(),
        "skipped_argmax": skip_tok.tolist(),
    }


def decision_span(baseline_out, skipped_out, phase: Literal["encode", "decode"]):
    """Build a verified decision-span record for one (prompt, bypass, phase)
    cell: which exact decision positions changed argmax, by how much the
    margin moved, and whether the phase is even comparable (not unmeasured).

    This is the thing a quiet-residual or low-mean-NLL summary cannot give
    you: a concrete list of decision indices where the bypass actually
    flips the chosen token, versus ones where it only perturbed the margin.
    Per the spec this must be reported per phase/tool/position, not
    collapsed into one scalar average across all tokens.
    """
    if phase == "encode":
        base_list = [baseline_out["encode_logits"]]
        skip_list = [skipped_out["encode_logits"]]
    else:
        if baseline_out.get("decode_unmeasured") or skipped_out.get("decode_unmeasured"):
            return {
                "phase": "decode",
                "unmeasured": True,
                "reason": skipped_out.get("decode_error") or baseline_out.get("decode_error"),
                "positions": [],
            }
        base_list = baseline_out["decode_logits"]
        skip_list = skipped_out["decode_logits"]

    positions = []
    for idx, (b, s) in enumerate(zip(base_list, skip_list)):
        cmp = compare_margins(b, s)
        positions.append(
            {
                "position": idx,
                "argmax_changed": cmp["argmax_changed"],
                "baseline_argmax": cmp["baseline_argmax"],
                "skipped_argmax": cmp["skipped_argmax"],
                "margin_delta": [
                    sm - bm for bm, sm in zip(cmp["baseline_margin"], cmp["skipped_margin"])
                ],
            }
        )
    return {
        "phase": phase,
        "unmeasured": False,
        "positions": positions,
        "any_decision_changed": any(p["argmax_changed"] for p in positions),
        "n_decisions_changed": sum(1 for p in positions if p["argmax_changed"]),
        "n_positions": len(positions),
    }
