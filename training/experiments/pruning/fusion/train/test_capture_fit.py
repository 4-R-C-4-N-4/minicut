"""CPU-only toy tests for capture_fit.py. No real weights, no GPU, no network.

All models are tiny randomly-initialized LlamaForCausalLM instances built
from a from-scratch LlamaConfig (num_hidden_layers small). All datasets are
synthetic token-id jsonl written to a tmp_path. Nothing here touches the
real minicut repo weights or any real corpus.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import capture_fit as cf

from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaForCausalLM


def make_toy_model(num_layers=6, seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        hidden_act="silu",
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def write_jsonl(path: Path, rows: list[dict]) -> str:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return cf.sha256_file(path)


def synth_rows(n, seq_len=10, vocab=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(n):
        ids = torch.randint(1, vocab, (seq_len,), generator=g).tolist()
        rows.append({"input_ids": ids, "attention_mask": [1] * seq_len})
    return rows


def model_loader_factory(model, pad_id=0):
    def loader(base_path, device):
        return model.to(device), pad_id, len(model.model.layers)
    return loader


# --------------------------------------------------------------------------- #

def test_capture_pairs_shapes_and_realism():
    model = make_toy_model(num_layers=6)
    pairs = [(1, 2), (4, 5)]
    rows = [cf.ToyRow(input_ids=r["input_ids"], attention_mask=r["attention_mask"]) for r in synth_rows(3)]
    batch = cf.collate(rows, pad_id=0, device=torch.device("cpu"))
    caps = cf.capture_pairs(model, pairs, batch)
    assert [c.lo for c in caps] == [1, 4]
    for c in caps:
        assert c.hidden_states.shape == c.target_hidden_states.shape
        assert c.position_embeddings[0].shape[1] == batch["input_ids"].shape[1]
        assert c.attention_mask.shape[-1] == batch["input_ids"].shape[1]

    # Realism check: run the *captured* entrance hidden state through the
    # same two teacher layers and confirm it reproduces the captured target
    # exactly (entrance already reflects everything before layer `lo`).
    cap12 = [c for c in caps if c.lo == 1][0]
    with torch.no_grad():
        hidden = cap12.hidden_states
        for idx in (1, 2):
            out = model.model.layers[idx](
                hidden, attention_mask=cap12.attention_mask,
                position_ids=cap12.position_ids, position_embeddings=cap12.position_embeddings,
            )
            hidden = out[0] if isinstance(out, tuple) else out
    assert torch.allclose(cap12.target_hidden_states, hidden, atol=1e-5)


def test_validate_pairs_rejects_overlap_and_nonadjacent():
    with pytest.raises(ValueError):
        cf.validate_pairs([(1, 2), (2, 3)], num_layers=6)  # overlap
    with pytest.raises(ValueError):
        cf.validate_pairs([(1, 3)], num_layers=6)  # not adjacent
    with pytest.raises(ValueError):
        cf.validate_pairs([(5, 6)], num_layers=6)  # out of range
    cf.validate_pairs([(0, 1), (3, 4)], num_layers=6)  # ok, arbitrary nonoverlapping


def test_masked_normalized_fp32_error_masks_padding():
    pred = torch.zeros(1, 4, 2)
    target = torch.ones(1, 4, 2)
    mask_full = torch.ones(1, 4)
    mask_partial = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    pred[0, 2:] = 999.0  # garbage in masked-out region
    target[0, 2:] = -999.0
    e_full_bad = cf.masked_normalized_fp32_error(pred, target, mask_full)
    e_masked = cf.masked_normalized_fp32_error(pred, target, mask_partial)
    assert e_masked < e_full_bad  # masking excludes the garbage region
    with pytest.raises(ValueError):
        cf.masked_normalized_fp32_error(pred, target, torch.zeros(1, 4))


def test_train_blocks_changes_only_targeted_layers_and_lowers_loss():
    model = make_toy_model(num_layers=6, seed=1)
    pairs = [(1, 2), (4, 5)]
    before = {i: {k: v.clone() for k, v in l.state_dict().items()} for i, l in enumerate(model.model.layers)}

    rows = [cf.ToyRow(**r) for r in synth_rows(16, seed=2)]
    result = cf.train_blocks(
        model, pairs, rows, total_updates=20, device=torch.device("cpu"),
        pad_id=0, lr=5e-3, batch_size=4, seed=7,
    )
    metrics = result["metrics"]
    assert metrics["updates_total"] == 20
    for hi in (2, 5):
        pm = metrics["per_pair"][str(hi)]
        assert pm["last_loss"] < pm["first_loss"], f"loss did not drop for block {hi}"

    # Teacher itself must be completely untouched.
    for i, layer in enumerate(model.model.layers):
        for k, v in layer.state_dict().items():
            assert torch.equal(v, before[i][k]), f"teacher layer {i} tensor {k} changed"

    # Trained blocks must have changed weights vs their pre-training (teacher) copy.
    states = result["states"]
    for hi, st in states.items():
        changed = any(
            not torch.equal(v, before[hi][k]) for k, v in st.block.state_dict().items()
        )
        assert changed, f"block {hi} weights unchanged after training"


def test_evaluate_local_fit_is_diagnostic_only_no_grad_side_effects():
    model = make_toy_model(num_layers=6, seed=3)
    pairs = [(0, 1)]
    train_rows = [cf.ToyRow(**r) for r in synth_rows(8, seed=4)]
    check_rows = [cf.ToyRow(**r) for r in synth_rows(4, seed=5)]
    result = cf.train_blocks(model, pairs, train_rows, total_updates=10, device=torch.device("cpu"), pad_id=0, seed=9)
    snapshot = {k: v.clone() for k, v in result["states"][1].block.state_dict().items()}
    fit = cf.evaluate_local_fit(model, pairs, result["states"], check_rows, torch.device("cpu"), pad_id=0)
    assert set(fit.keys()) == {"1"}
    assert fit["1"] >= 0
    # Evaluating on check data must not change any trained weights.
    for k, v in result["states"][1].block.state_dict().items():
        assert torch.equal(v, snapshot[k])


def test_save_trained_blocks_keys_use_original_indices():
    model = make_toy_model(num_layers=6, seed=11)
    pairs = [(1, 2), (4, 5)]
    rows = [cf.ToyRow(**r) for r in synth_rows(8, seed=12)]
    result = cf.train_blocks(model, pairs, rows, total_updates=4, device=torch.device("cpu"), pad_id=0, seed=1)
    out_path = Path("/home/ivy/.hermes/cache/scratch/minicut-s2/fusion/train/_toy_out.safetensors")
    keys = cf.save_trained_blocks(result["states"], out_path)
    assert set(keys.keys()) == {"2", "5"}
    for hi_str, ks in keys.items():
        for k in ks:
            assert k.startswith(f"model.layers.{hi_str}.")
    from safetensors.torch import load_file
    loaded = load_file(str(out_path))
    assert set(loaded.keys()) == set(keys["2"]) | set(keys["5"])
    out_path.unlink()


def test_load_jsonl_rows_rejects_malformed_and_nonpositive_causal_length(tmp_path):
    bad1 = tmp_path / "bad1.jsonl"
    bad1.write_text("not json\n")
    with pytest.raises(ValueError):
        cf.load_jsonl_rows(bad1, max_len=100)

    bad2 = tmp_path / "bad2.jsonl"
    bad2.write_text(json.dumps({"no_input_ids": True}) + "\n")
    with pytest.raises(ValueError):
        cf.load_jsonl_rows(bad2, max_len=100)

    bad3 = tmp_path / "bad3.jsonl"  # all-zero attention mask: no positive causal length
    bad3.write_text(json.dumps({"input_ids": [1, 2, 3], "attention_mask": [0, 0, 0]}) + "\n")
    with pytest.raises(ValueError):
        cf.load_jsonl_rows(bad3, max_len=100)

    bad4 = tmp_path / "bad4.jsonl"  # mismatched mask length
    bad4.write_text(json.dumps({"input_ids": [1, 2, 3], "attention_mask": [1, 1]}) + "\n")
    with pytest.raises(ValueError):
        cf.load_jsonl_rows(bad4, max_len=100)

    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps({"input_ids": [1, 2, 3]}) + "\n")
    rows = cf.load_jsonl_rows(good, max_len=100)
    assert len(rows) == 1 and rows[0].attention_mask == [1, 1, 1]


def test_verify_hash_rejects_mismatch(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text("hello\n")
    real = cf.sha256_file(p)
    cf.verify_hash(p, real, "test")  # ok
    with pytest.raises(ValueError):
        cf.verify_hash(p, "0" * 64, "test")


def test_full_cli_end_to_end_toy_run(tmp_path):
    model = make_toy_model(num_layers=6, seed=42)
    train_path = tmp_path / "train.jsonl"
    check_path = tmp_path / "check.jsonl"
    train_sha = write_jsonl(train_path, synth_rows(20, seed=100))
    check_sha = write_jsonl(check_path, synth_rows(6, seed=200))
    out_path = tmp_path / "trained.safetensors"

    before = {i: {k: v.clone() for k, v in l.state_dict().items()} for i, l in enumerate(model.model.layers)}

    argv = [
        "--base", "unused-toy-path",
        "--train", str(train_path), "--train-sha256", train_sha,
        "--check", str(check_path), "--check-sha256", check_sha,
        "--out", str(out_path),
        "--updates", "20",
        "--device", "cpu",
        "--pairs", "1-2,4-5",
        "--batch-size", "4",
        "--seed", "0",
    ]
    metrics = cf.run_cli(argv, model_loader_factory(model))

    assert metrics["train"]["updates_total"] == 20
    assert set(metrics["train"]["per_pair"].keys()) == {"2", "5"}
    for hi in ("2", "5"):
        pm = metrics["train"]["per_pair"][hi]
        assert pm["last_loss"] < pm["first_loss"]
    assert set(metrics["check_diagnostic_only_local_fit"].keys()) == {"2", "5"}
    assert metrics["provenance"]["train_sha256"] == train_sha
    assert metrics["provenance"]["check_sha256"] == check_sha
    assert metrics["provenance"]["pairs"] == [(1, 2), (4, 5)]

    assert out_path.exists()
    meta_path = out_path.with_suffix(".metrics.json")
    assert meta_path.exists()
    reloaded = json.loads(meta_path.read_text())
    assert reloaded["provenance"]["updates_requested"] == 20

    from safetensors.torch import load_file
    loaded = load_file(str(out_path))
    assert all(k.startswith("model.layers.2.") or k.startswith("model.layers.5.") for k in loaded)

    # All non-trained teacher layers must be bit-identical to before training.
    for i, layer in enumerate(model.model.layers):
        if i in (2, 5):
            continue
        for k, v in layer.state_dict().items():
            assert torch.equal(v, before[i][k])


def test_cli_rejects_bad_train_hash(tmp_path):
    model = make_toy_model(num_layers=6, seed=1)
    train_path = tmp_path / "train.jsonl"
    check_path = tmp_path / "check.jsonl"
    write_jsonl(train_path, synth_rows(5))
    check_sha = write_jsonl(check_path, synth_rows(3))
    argv = [
        "--base", "unused",
        "--train", str(train_path), "--train-sha256", "0" * 64,
        "--check", str(check_path), "--check-sha256", check_sha,
        "--out", str(tmp_path / "o.safetensors"),
        "--updates", "2", "--device", "cpu", "--pairs", "0-1",
    ]
    with pytest.raises(ValueError):
        cf.run_cli(argv, model_loader_factory(model))


def test_cli_rejects_overlapping_pairs(tmp_path):
    model = make_toy_model(num_layers=6, seed=1)
    train_path = tmp_path / "train.jsonl"
    check_path = tmp_path / "check.jsonl"
    train_sha = write_jsonl(train_path, synth_rows(5))
    check_sha = write_jsonl(check_path, synth_rows(3))
    argv = [
        "--base", "unused",
        "--train", str(train_path), "--train-sha256", train_sha,
        "--check", str(check_path), "--check-sha256", check_sha,
        "--out", str(tmp_path / "o.safetensors"),
        "--updates", "2", "--device", "cpu", "--pairs", "0-1,1-2",
    ]
    with pytest.raises(ValueError):
        cf.run_cli(argv, model_loader_factory(model))


def test_resolve_device_rejects_uuid_style_and_cpu_ok():
    assert cf.resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        cf.resolve_device("cuda:GPU-1234abcd-ef00-1111-2222-333344445555")
