#!/usr/bin/env python3
"""Repair the 13 v3_amb_cut_first / clarify_reading rows in train_verified_v3
to canonical RemoveFirst cut_out (phrasebook: "of" and "off" mean the same).

Verifies with the Rust `minicut meaning` binary (core semantics witness) and
with minicut/validate.py (schema/semantic validator), then asserts row order
and byte identity of every other line and of all non-assistant message
content in the 13 changed lines.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/ivy/Work/minicut")
sys.path.insert(0, str(ROOT))
from minicut.validate import validate  # noqa: E402

OUT = Path("/home/ivy/.hermes/cache/scratch/minicut-v3-label-repair-data")
ROWS = ROOT / "training/train_verified_v3.jsonl"
META = ROOT / "training/train_verified_v3_meta.jsonl"
MINICUT_BIN = ROOT / "target/debug/minicut"

FIXTURE_DURATION_S = {
    "base_30s": 30, "silent_30s": 30, "portrait_30s": 30, "short_10s": 10,
    "long_60s_1080p": 60,
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    row_lines = ROWS.read_text().splitlines()
    meta_lines = META.read_text().splitlines()
    assert len(row_lines) == len(meta_lines) == 2319, (len(row_lines), len(meta_lines))

    orig_rows_sha = sha256_file(ROWS)
    orig_meta_sha = sha256_file(META)

    target_idx = []  # 0-based line indices
    for i, meta_line in enumerate(meta_lines):
        meta = json.loads(meta_line)
        if meta.get("template_id") == "v3_amb_cut_first" and meta.get("kind") == "clarify_reading":
            target_idx.append(i)
    assert len(target_idx) == 13, f"expected 13 rows, found {len(target_idx)}: {target_idx}"

    report = {"changed_lines_1based": [i + 1 for i in target_idx], "rows": []}
    new_row_lines = list(row_lines)
    conflict_errors = []

    import re
    pat = re.compile(r"^cut the first ([\d.]+) seconds of (\S+)$")

    for idx in target_idx:
        row = json.loads(row_lines[idx])
        meta = json.loads(meta_lines[idx])
        messages = row["messages"]
        system_msg, user_msg, assistant_msg = messages
        prompt = user_msg["content"]
        m = pat.match(prompt)
        assert m, f"line {idx+1}: prompt does not match expected pattern: {prompt!r}"
        secs_str, fname = m.group(1), m.group(2)
        secs = float(secs_str)
        stem = fname.rsplit(".", 1)[0]
        ext = fname.rsplit(".", 1)[1]
        out_fname = f"{stem}_cut_out.{ext}"

        # Cross-check against meta's recorded intent ms value.
        intent = meta["intent"]  # "RemoveFirst { ms: N }|KeepFirst { ms: N }"
        ms = int(intent.split("ms: ")[1].split(" ")[0])
        assert abs(ms / 1000.0 - secs) < 1e-9, f"line {idx+1}: ms {ms} vs secs {secs} mismatch"

        new_assistant = {
            "tool": "cut_out",
            "input": fname,
            "start": 0.0,
            "end": secs,
            "output": out_fname,
        }
        new_assistant_content = json.dumps(new_assistant)

        # 1) Conflicting-prompt check: no other row in the dataset shares this
        # exact prompt with a different (non clarify_reading) assistant label.
        for j, other_line in enumerate(row_lines):
            if j == idx:
                continue
            try:
                other = json.loads(other_line)
            except Exception:
                continue
            if other["messages"][1]["content"] == prompt:
                conflict_errors.append((idx + 1, j + 1, prompt))

        # 2) Schema/semantic validator (minicut/validate.py), no probe needed
        # for shape; duration check needs a probe-like object.
        class FakeProbe:
            def __init__(self, duration_s):
                self.duration_s = duration_s
        fixture = meta.get("fixture")
        duration_s = FIXTURE_DURATION_S[fixture]
        errors = validate(new_assistant, FakeProbe(duration_s), ROOT)
        if errors:
            conflict_errors.append((idx + 1, "validate.py", errors))

        # 3) Rust core semantics witness: `minicut meaning` must report kept
        # == [[ms, duration_ms]], exactly RemoveFirst{ms}'s intent_survives.
        probe_json = json.dumps({
            "duration_s": duration_s, "width": 1280, "height": 720, "has_audio": True,
        })
        call_json = json.dumps(new_assistant)
        proc = subprocess.run(
            [str(MINICUT_BIN), "meaning", "--call", call_json, "--probe", probe_json],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode != 0:
            conflict_errors.append((idx + 1, "minicut meaning failed", proc.stderr))
        else:
            kept = json.loads(proc.stdout)["kept"]
            duration_ms = duration_s * 1000
            expected_kept = [[ms, duration_ms]]
            if kept != expected_kept:
                conflict_errors.append((idx + 1, "meaning mismatch", kept, expected_kept))

        new_messages = [system_msg, user_msg, {"role": "assistant", "content": new_assistant_content}]
        assert system_msg == row["messages"][0]
        assert user_msg == row["messages"][1]
        new_row = {"messages": new_messages}
        new_row_line = json.dumps(new_row)
        new_row_lines[idx] = new_row_line

        report["rows"].append({
            "line_1based": idx + 1,
            "template_id": meta["template_id"],
            "fixture": fixture,
            "prompt": prompt,
            "old_assistant": assistant_msg["content"],
            "new_assistant": new_assistant_content,
            "meaning_kept": kept if proc.returncode == 0 else None,
        })

    if conflict_errors:
        print("CONFLICTS / FAILURES FOUND:")
        for c in conflict_errors:
            print(" ", c)
        sys.exit(1)

    # Write repaired dataset (rows change; meta is untouched/unchanged).
    new_rows_text = "".join(l + "\n" for l in new_row_lines)
    out_rows = OUT / "train_verified_v3.repaired.jsonl"
    out_rows.write_text(new_rows_text)

    # Byte-identity / order assertions for the other 2306 lines.
    changed_set = set(target_idx)
    mismatches = []
    for i, (old, new) in enumerate(zip(row_lines, new_row_lines)):
        if i in changed_set:
            continue
        if old != new:
            mismatches.append(i + 1)
    assert not mismatches, f"unexpected changes at lines: {mismatches}"
    assert len(new_row_lines) == len(row_lines) == 2319

    # meta file must be byte-identical (we never touch it).
    assert sha256_file(META) == orig_meta_sha

    report["sha256"] = {
        "train_verified_v3.jsonl_original": orig_rows_sha,
        "train_verified_v3_meta.jsonl_original": orig_meta_sha,
        "train_verified_v3.jsonl_original_recheck": sha256_file(ROWS),
        "train_verified_v3.repaired.jsonl": sha256_file(out_rows),
    }
    report["other_2306_lines_unchanged"] = True
    report["total_lines"] = len(new_row_lines)
    report["changed_count"] = len(target_idx)

    (OUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    print("OK: 13 rows repaired and verified; manifest.json written.")


if __name__ == "__main__":
    main()
