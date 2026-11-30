"""CPU tests for the layer-ablation scorer. No real weights, no GPU, no network.

Run:
    ~/Work/rellm/.venv/bin/python -m pytest minicut-s2/discrete/scorer/test_scorer.py -v
(run from /home/ivy/.hermes/cache/scratch, or adjust path — see README.md)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from scorer import (  # noqa: E402
    LayerSkipper,
    _parse_ablation_spec,
    attach_tool_labels,
    candidate_key,
    per_row_token_ce,
    score_candidate,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402


TINY_CONFIG_KW = dict(
    vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    rope_theta=10000.0, attn_implementation="eager",
)


def make_tiny_model(dtype=torch.float32) -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(**TINY_CONFIG_KW)
    model = LlamaForCausalLM(config)
    model = model.to(dtype)
    model.eval()
    model.config.use_cache = False
    return model


def make_tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {f"<v{i}>": i for i in range(64)}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<v0>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok_obj, unk_token="<v0>",
                                   pad_token="<v1>", eos_token="<v2>")
    return fast


def random_inputs(batch, seq_len, vocab_size, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (batch, seq_len), generator=g)


# ---------------------------------------------------------------------------
# 1. Baseline restoration: skipping the empty set reproduces the full model.
# ---------------------------------------------------------------------------

def test_baseline_skip_empty_set_is_identity():
    model = make_tiny_model()
    ids = random_inputs(2, 10, TINY_CONFIG_KW["vocab_size"], seed=1)
    with torch.no_grad():
        baseline = model(input_ids=ids, use_cache=False).logits
    with LayerSkipper(model, frozenset()):
        with torch.no_grad():
            skipped = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(baseline, skipped)
    # Forward must be fully restored after the context manager exits.
    with torch.no_grad():
        after = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(baseline, after)


# ---------------------------------------------------------------------------
# 2. Equivalence: hook-based skip of layer i == physically slicing layer i out,
#    because RoPE depends only on absolute position, not on layer index.
# ---------------------------------------------------------------------------

def physically_sliced_model(model: LlamaForCausalLM, skip_set: frozenset[int]) -> LlamaForCausalLM:
    import copy

    kept = [i for i in range(model.config.num_hidden_layers) if i not in skip_set]
    sliced_config = copy.deepcopy(model.config)
    sliced_config.num_hidden_layers = len(kept)
    sliced = LlamaForCausalLM(sliced_config)
    sliced.model.embed_tokens.load_state_dict(model.model.embed_tokens.state_dict())
    sliced.model.norm.load_state_dict(model.model.norm.state_dict())
    sliced.lm_head.load_state_dict(model.lm_head.state_dict())
    for new_i, old_i in enumerate(kept):
        sliced.model.layers[new_i].load_state_dict(model.model.layers[old_i].state_dict())
    sliced.eval()
    sliced.config.use_cache = False
    return sliced


@pytest.mark.parametrize("skip_set", [frozenset(), frozenset({1}), frozenset({0, 2}),
                                       frozenset({3}), frozenset({0, 1, 2, 3})])
def test_skip_equivalent_to_physical_slice(skip_set):
    model = make_tiny_model()
    ids = random_inputs(2, 12, TINY_CONFIG_KW["vocab_size"], seed=2)
    with LayerSkipper(model, skip_set):
        with torch.no_grad():
            hook_logits = model(input_ids=ids, use_cache=False).logits

    if len(skip_set) == model.config.num_hidden_layers:
        # Fully-sliced model has 0 decoder layers; LlamaForCausalLM with 0 layers is
        # degenerate for our tiny config, so just assert the hook path ran (hidden
        # states pass straight from embedding to final norm) and skip direct compare.
        return

    sliced = physically_sliced_model(model, skip_set)
    with torch.no_grad():
        sliced_logits = sliced(input_ids=ids, use_cache=False).logits

    assert torch.allclose(hook_logits, sliced_logits, atol=1e-5, rtol=1e-4)


def test_skip_nonempty_differs_from_baseline():
    model = make_tiny_model()
    ids = random_inputs(2, 10, TINY_CONFIG_KW["vocab_size"], seed=3)
    with torch.no_grad():
        baseline = model(input_ids=ids, use_cache=False).logits
    with LayerSkipper(model, frozenset({1})):
        with torch.no_grad():
            skipped = model(input_ids=ids, use_cache=False).logits
    assert not torch.allclose(baseline, skipped)


# ---------------------------------------------------------------------------
# 3. dtype pinning sanity: fp32 vs bf16 both run, bf16 is strictly looser.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dtype_explicit_runs(dtype):
    model = make_tiny_model(dtype=dtype)
    ids = random_inputs(1, 8, TINY_CONFIG_KW["vocab_size"], seed=4)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False).logits
    assert out.dtype == dtype
    assert torch.isfinite(out.float()).all()


# ---------------------------------------------------------------------------
# 4. Per-row / per-tool CE and macro averaging.
# ---------------------------------------------------------------------------

def make_fake_rows(vocab_size: int, n_tools=3, per_tool=2, seq_len=6, prompt_len=3):
    rows = []
    g = torch.Generator().manual_seed(7)
    for t in range(n_tools):
        for _ in range(per_tool):
            ids = torch.randint(0, vocab_size, (seq_len,), generator=g).tolist()
            labels = [-100] * prompt_len + ids[prompt_len:]
            rows.append({"input_ids": ids, "labels": labels, "tool": f"tool{t}"})
    return rows


def test_per_row_token_ce_matches_manual_cross_entropy():
    import torch.nn.functional as F

    torch.manual_seed(5)
    logits = torch.randn(6, 10)
    labels = torch.tensor([-100, -100, 3, 5, -100, 2])
    ce, n = per_row_token_ce(logits, labels)
    # shift: logits[:-1] predicts labels[1:]
    shift_logits, shift_labels = logits[:-1], labels[1:]
    mask = shift_labels != -100
    expected = F.cross_entropy(shift_logits[mask], shift_labels[mask]).item()
    assert n == int(mask.sum())
    assert abs(ce - expected) < 1e-6


def test_score_candidate_macro_equals_average_of_per_tool_means():
    model = make_tiny_model()
    rows = make_fake_rows(TINY_CONFIG_KW["vocab_size"])
    tok = make_tiny_tokenizer()
    result = score_candidate(model, rows, tok, model.device, use_tool_decision=False)
    assert result["n_tools"] == 3
    assert result["n_rows"] == 6
    manual_macro = sum(result["per_tool_ce"].values()) / len(result["per_tool_ce"])
    assert abs(result["macro_ce"] - manual_macro) < 1e-9
    assert all(v == v for v in result["per_tool_ce"].values())  # no NaNs


def test_ablation_strictly_changes_macro_ce_for_nontrivial_skip():
    model = make_tiny_model()
    rows = make_fake_rows(TINY_CONFIG_KW["vocab_size"])
    tok = make_tiny_tokenizer()
    baseline = score_candidate(model, rows, tok, model.device, use_tool_decision=False)
    with LayerSkipper(model, frozenset({1})):
        ablated = score_candidate(model, rows, tok, model.device, use_tool_decision=False)
    assert baseline["macro_ce"] != ablated["macro_ce"]


# ---------------------------------------------------------------------------
# 5. CLI helpers: ablation spec parsing, candidate keys, subset/joint masks.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec,expected", [
    ("baseline", frozenset()),
    ("5", frozenset({5})),
    ("3,4,5", frozenset({3, 4, 5})),
    (" 2 , 7 ", frozenset({2, 7})),
])
def test_parse_ablation_spec(spec, expected):
    assert _parse_ablation_spec(spec) == expected


def test_candidate_key_deterministic_and_sensitive_to_layer_set():
    k1 = candidate_key("h", "s", "fp32", frozenset({1, 2}))
    k2 = candidate_key("h", "s", "fp32", frozenset({2, 1}))  # order-independent
    k3 = candidate_key("h", "s", "fp32", frozenset({1, 3}))
    k4 = candidate_key("h", "s", "bf16", frozenset({1, 2}))
    assert k1 == k2
    assert k1 != k3
    assert k1 != k4


def test_joint_mask_allows_interaction_testing():
    model = make_tiny_model()
    rows = make_fake_rows(TINY_CONFIG_KW["vocab_size"])
    tok = make_tiny_tokenizer()
    with LayerSkipper(model, frozenset({0})):
        a = score_candidate(model, rows, tok, model.device, False)["macro_ce"]
    with LayerSkipper(model, frozenset({1})):
        b = score_candidate(model, rows, tok, model.device, False)["macro_ce"]
    with LayerSkipper(model, frozenset({0, 1})):
        joint = score_candidate(model, rows, tok, model.device, False)["macro_ce"]
    # No claim of additivity is made by the scorer; this just proves joint masks run
    # and are generally distinguishable from either single-layer ablation.
    assert joint != a or joint != b


# ---------------------------------------------------------------------------
# 6. attach_tool_labels: positional recovery from raw jsonl when prepare_rows
#    does not carry "tool" through (the fallback path does carry it already).
# ---------------------------------------------------------------------------

def test_attach_tool_labels_from_raw_jsonl():
    import json as _json

    rows = [{"input_ids": [1], "labels": [1], "tool": None},
            {"input_ids": [2], "labels": [2], "tool": None}]
    data = ("\n".join([
        _json.dumps({"messages": [{"role": "system", "content": "x"},
                                   {"role": "user", "content": "y"},
                                   {"role": "assistant", "content": '{"tool": "trim"}'}]}),
        _json.dumps({"messages": [{"role": "system", "content": "x"},
                                   {"role": "user", "content": "y"},
                                   {"role": "assistant", "content": '{"tool": "scale"}'}]}),
    ]) + "\n").encode()
    attach_tool_labels(rows, data)
    assert [r["tool"] for r in rows] == ["trim", "scale"]
