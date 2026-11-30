MiniCut v3 label-repair (13 rows): provenance
================================================

Scope
-----
Repo: /home/ivy/Work/minicut @ c0c1ba7 (clean, no tracked edits made to the repo).
Input (frozen, untouched): training/train_verified_v3.jsonl (2319 lines),
training/train_verified_v3_meta.jsonl (2319 lines, byte-identical before/after).
Selection: the 13 rows where meta.template_id == "v3_amb_cut_first" and
meta.kind == "clarify_reading" (lines 16,36,121,280,640,643,649,705,728,
1335,1351,1729,1916, 1-based).

Why these 13 are wrong
-----------------------
docs/plans/2026-11-25-phrasebook.md (the accepted plan) and
crates/minicut/src/phrasebook.rs classify "cut the first N seconds of X" and
"cut the first N seconds off X" identically: Reading::Remove (rule 2, a verb
naming a part taken away). This is asserted by the committed Rust unit test
`phrasebook::tests::of_and_off_read_the_same` (of == off). eval/PILOT_BOARD.md
documents the resulting failure mode: the ambiguous "of" wording was taught
as a clarify, but the verified labelling core has no of/off distinction, so
the wording should never have produced a clarify_reading row — it is the
*same* canonical RemoveFirst -> cut_out row as its "off" counterpart
(verified e.g. lines 17,30,37,48 of the same file: "cut the first N seconds
off X" -> {"tool":"cut_out","input":X,"start":0.0,"end":N,"output":X_cut_out}).

Repair
------
For each of the 13 rows, kept system+user messages byte-identical; replaced
only the assistant message with the canonical cut_out call built the same
way the verified "off" partner rows are: start=0.0, end=<N from the prompt>,
input=<file>, output=<stem>_cut_out.<ext>. Cross-checked N against the row's
own meta.intent "RemoveFirst { ms: ... }" value (ms/1000 == N exactly for all
13 rows) — so the repair uses the dataset's own already-verified intent, not
a new judgement call.

Verification gates (script: repair.py in this dir)
---------------------------------------------------
1. Conflicting-prompt check: scanned the full 2319-row prompt set for any
   other row sharing one of the 13 prompts with a different assistant label.
   Zero conflicts found.
2. Schema/semantic validator: minicut/validate.py validate() on each new
   assistant call (shape, allowed keys, 0 <= start < end <= duration using
   the row's fixture duration from factory/generate.py FIXTURES). Zero
   errors on all 13.
3. Rust core semantics witness: `cargo build -p minicut --bin minicut`,
   then `target/debug/minicut meaning --call <new_call_json> --probe
   <fixture_probe_json>` for each row. All 13 report
   kept == [[ms, duration_ms]], exactly Intent::RemoveFirst{ms}'s
   intent_survives spec in crates/minicut-core/src/lib.rs (t >= ms survives).
   This is the same binary/spec exercised by crates/minicut/tests/meaning.rs.
   Command used to build: `cargo build -p minicut --bin minicut` (CPU, no
   network — workspace already vendored/cached; build succeeded, 0.00s
   incremental, binary pre-existed at target/debug/minicut).
4. Byte-identity / order: asserted the other 2306 lines of
   train_verified_v3.jsonl are byte-for-byte unchanged and in the same order;
   asserted train_verified_v3_meta.jsonl is fully byte-identical (sha256
   unchanged) — meta was never written to.
5. Tokenizer preflight (offline, CPU, pinned snapshot): ran with
   ~/Work/rellm/.venv/bin/python3, HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1,
   AutoTokenizer.from_pretrained(
     "/home/ivy/.cache/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/42433e90dad95123ab87729fd7011e7110629556",
     trust_remote_code=True)
   Applied the chat template and tokenized all 13 repaired rows; each
   assistant message re-parses as valid JSON; token counts 142-147 per row,
   no exceptions, no network access attempted (offline flags set, local
   snapshot path used directly).

Outputs in this directory
--------------------------
- repair.py                         the full repair + verification script
- train_verified_v3.repaired.jsonl   2319 lines; only the 13 target lines
                                      differ from training/train_verified_v3.jsonl
- manifest.json                     machine-readable: changed line numbers,
                                      per-row old/new assistant content,
                                      per-row minicut-meaning "kept" result,
                                      sha256 of original rows/meta files and
                                      of the repaired rows file
- PROVENANCE.md                     this file

Not done (per task scope)
--------------------------
- training/train_verified_v3.jsonl in the repo was NOT modified (repaired
  copy lives only in this scratch dir).
- eval/ and release/ code was not read or touched.
- No training run was launched.
