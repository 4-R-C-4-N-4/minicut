"""CPU toy tests for the read-only activation probe (no network, no GPU).

Uses a tiny randomly-initialized LlamaForCausalLM (2 layers, hidden=32)
so this runs in seconds on CPU and exercises the real skip_layers /
encode_then_decode code path against a protected-layer rank+check
style sanity screen, before anything touches the real 38-layer teacher.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.activation_probe import (  # noqa: E402
    SkipSpec,
    compare_margins,
    decision_span,
    encode_then_decode,
    skip_layers,
)


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def _toy_inputs(n_decode=3):
    torch.manual_seed(1)
    input_ids = torch.randint(0, 64, (1, 6))
    attention_mask = torch.ones_like(input_ids)
    # Same forced continuation used by every arm -- a paired diagnostic
    # requires every bypass to be scored against the identical true
    # continuation, never its own (possibly diverged) free-running argmax.
    forced_decode_ids = torch.randint(0, 64, (1, n_decode))
    return input_ids, attention_mask, forced_decode_ids


def test_skip_layers_restores_forward_after_context_exit():
    model = _tiny_model()
    layers = model.model.layers
    assert "forward" not in layers[0].__dict__  # unpatched: inherited bound method
    with skip_layers(model, [SkipSpec(0, "block")]):
        assert "forward" in layers[0].__dict__  # patched: instance-level override
    assert "forward" not in layers[0].__dict__  # restored to the class method


def test_duplicate_joint_layer_fails_without_patching():
    model = _tiny_model()
    with pytest.raises(ValueError, match="duplicate"):
        with skip_layers(model, [SkipSpec(0, "block"), SkipSpec(0, "attention")]):
            pass
    assert "forward" not in model.model.layers[0].__dict__


def test_block_skip_changes_output_vs_baseline():
    model = _tiny_model()
    input_ids, attention_mask, forced = _toy_inputs(n_decode=2)
    baseline = encode_then_decode(model, input_ids, attention_mask, forced)
    skipped = encode_then_decode(
        model, input_ids, attention_mask, forced,
        specs=[SkipSpec(1, "block")],
    )
    cmp = compare_margins(baseline["encode_logits"], skipped["encode_logits"])
    # Skipping a whole block must not be a no-op on a generic (non-residual-identity) layer.
    assert not torch.allclose(baseline["encode_logits"], skipped["encode_logits"])
    assert "argmax_changed" in cmp


def test_attention_only_and_mlp_only_skip_are_distinct_from_block_skip():
    model = _tiny_model()
    input_ids, attention_mask, forced = _toy_inputs(n_decode=1)
    baseline = encode_then_decode(model, input_ids, attention_mask, forced)
    block = encode_then_decode(model, input_ids, attention_mask, forced,
                                specs=[SkipSpec(2, "block")])
    attn = encode_then_decode(model, input_ids, attention_mask, forced,
                               specs=[SkipSpec(2, "attention")])
    mlp = encode_then_decode(model, input_ids, attention_mask, forced,
                              specs=[SkipSpec(2, "mlp")])
    logits = [baseline["encode_logits"], block["encode_logits"], attn["encode_logits"], mlp["encode_logits"]]
    for i in range(len(logits)):
        for j in range(i + 1, len(logits)):
            assert not torch.allclose(logits[i], logits[j]), f"variant {i} vs {j} identical, skip had no effect"


def test_joint_candidate_combines_multiple_layer_bypasses():
    # A joint candidate tests several SkipSpecs together in one forward
    # pass (not just one layer at a time) -- required by the live screen
    # spec before calling a shortlist "jointly tested".
    model = _tiny_model()
    input_ids, attention_mask, forced = _toy_inputs(n_decode=2)
    baseline = encode_then_decode(model, input_ids, attention_mask, forced)
    single = encode_then_decode(model, input_ids, attention_mask, forced,
                                 specs=[SkipSpec(1, "attention")])
    joint = encode_then_decode(
        model, input_ids, attention_mask, forced,
        specs=[SkipSpec(1, "attention"), SkipSpec(2, "mlp")],
    )
    assert not torch.allclose(baseline["encode_logits"], joint["encode_logits"])
    # The joint candidate's effect must not collapse to exactly the single-spec effect.
    assert not torch.allclose(single["encode_logits"], joint["encode_logits"])
    span = decision_span(baseline, joint, phase="decode")
    assert span["unmeasured"] is False
    assert span["n_positions"] == 2


def test_encode_and_decode_metrics_are_reported_separately():
    model = _tiny_model()
    input_ids, attention_mask, forced = _toy_inputs(n_decode=3)
    out = encode_then_decode(model, input_ids, attention_mask, forced,
                              specs=[SkipSpec(0, "mlp")])
    assert out["encode_logits"].shape == (1, 64)
    assert len(out["decode_logits"]) == 3
    for step_logits in out["decode_logits"]:
        assert step_logits.shape == (1, 64)
    # cache_len_after_encode must be measured right after prefill, not after
    # the whole decode loop -- the bug this test guards against previously
    # mislabeled the post-decode cache length as "after encode".
    assert out["cache_len_after_encode"] == input_ids.shape[1]
    assert out["cache_len_after_decode"] == input_ids.shape[1] + 3


def test_phase_metrics_report_real_separate_timings_and_counts():
    model = _tiny_model()
    input_ids, attention_mask, forced = _toy_inputs(n_decode=2)
    out = encode_then_decode(model, input_ids, attention_mask, forced)
    pm = out["phase_metrics"]
    assert pm["n_encode_tokens"] == input_ids.shape[1]
    assert pm["encode_seconds"] > 0
    assert pm["n_decode_steps_requested"] == 2
    assert pm["n_decode_steps_measured"] == 2
    assert pm["decode_seconds"] > 0
    # Encode and decode must be two independently measured spans, not one
    # blended number -- guard against them accidentally being equal/aliased.
    assert pm["encode_seconds"] != pm["decode_seconds"]


def test_decision_span_flags_which_exact_positions_changed():
    model = _tiny_model()
    input_ids, attention_mask, forced = _toy_inputs(n_decode=2)
    baseline = encode_then_decode(model, input_ids, attention_mask, forced)
    skipped = encode_then_decode(model, input_ids, attention_mask, forced,
                                  specs=[SkipSpec(1, "block")])
    enc_span = decision_span(baseline, skipped, phase="encode")
    dec_span = decision_span(baseline, skipped, phase="decode")
    assert enc_span["n_positions"] == 1
    assert dec_span["n_positions"] == 2
    assert dec_span["unmeasured"] is False
    for span in (enc_span, dec_span):
        for p in span["positions"]:
            assert "argmax_changed" in p and "margin_delta" in p


def test_broken_cache_under_bypass_is_reported_unmeasured_not_silently_wrong():
    # Simulate a bypass that corrupts the cache mid-decode (e.g. a hand-written
    # forward that forgets to update past_key_values consistently). The
    # contract is: report decode as unmeasured, never surface numbers from
    # a cache that is no longer in a valid state for this arm.
    model = _tiny_model()
    input_ids, attention_mask, forced = _toy_inputs(n_decode=2)

    layers = model.model.layers
    n_prompt_tokens = input_ids.shape[1]
    orig_forward = type(layers[0]).forward

    def break_only_on_decode(self, hidden_states, **kwargs):
        # Let prefill through untouched; break only once decode starts
        # feeding single forced tokens -- the scenario this guard exists for.
        if hidden_states.shape[1] == 1:
            raise RuntimeError("simulated cache corruption under bypass")
        return orig_forward(self, hidden_states, **kwargs)

    layers[0].forward = break_only_on_decode.__get__(layers[0], type(layers[0]))
    try:
        out = encode_then_decode(model, input_ids, attention_mask, forced)
    finally:
        layers[0].__dict__.pop("forward", None)

    assert out["decode_unmeasured"] is True
    assert out["decode_error"] is not None
    assert out["decode_logits"] == []


def test_protected_layers_can_be_skipped_too_but_are_flagged_by_caller():
    # This module enforces no protection itself -- callers decide which
    # indices are off-limits (e.g. the pinned [5, 15, 29, 34] set) and
    # must filter SkipSpec lists themselves before calling skip_layers.
    protected = {5, 15, 29, 34}
    requested = [SkipSpec(5, "block"), SkipSpec(7, "attention")]
    allowed = [s for s in requested if s.layer_index not in protected]
    assert allowed == [SkipSpec(7, "attention")]
