# MiniCut pruning: completed experiment evidence

These are saved-run results, not a new replay. Diagnostic runs used the RTX 4070 and frozen 200-case `intent_v2` dev roster. Paths below are relative to the original experiment root (`minicut-s2` scratch, except the qualification summary under `training/output`). Full traces and weights remain local. The standalone BF16 reference is not the qualified base-plus-adapter artifact.

| Run | Result | Saved report and SHA-256 |
|---|---|---|
| Reference qualification | Repaired v3 seed 1: historical dev 189/200; release 34/38 vs stock 25/38, no stock pass lost, 38/38 source files preserved per arm | `v3-label-repair-qualification-20261126-202203/summary.json` `2320839518a858a4d133d591b1b9db4eb5fb6b76b8c10d15c5d5e9b1c5825891` |
| S2 precision replay | Recovered BF16 168/200 (2 inversions) vs its Q4_K_M 160/200 (4 inversions); both missed 8 required clarifications; BF16 gained 13 and lost 5 vs Q4. Qualified same-device replay 188/200 | `precision-ab.eHBezE/dev/report.json` `43f4e843cf275480a245cb1c00cac4d1255babf178cf60218a830aaf09ea8cf1` |
| S2 BF16 attribution | 42-layer merged 190/200 → 24-layer slice 0/200 → recovered 168/200. First comparison aborted after exports; these are scores recovered from verified saved traces, not a successful initial job | `bf16-attribution.qmMeao/dev/recovered-report.json` `00793645d1d6281160c4b1876754f5d308bddd0bcf844941fa76246ecf736aa9` |
| Fusion 40 | 189 vs deletion 187 (+2/−0) and merged42 190. No inversions; three inadequate required clarifications. 4,850,225,312 bytes | `fusion/run.xRmCdl/dev/report.json` `943eb3bda572f5c40710a159b1216dee698d623f77a8f9144f6a9bc715eb7796` |
| Fusion 38 | 188 vs deletion 176 (+12/−0) and fused40 189. No inversions; same three inadequate required clarifications. One scale-argument loss vs fused40 (`eval_unseen_combo-026`). 4,661,447,808 bytes | `fusion/next38/run.bUQOYN/dev/report.json` `6b437bf042f4d98b7ae59e03015e864f273f1b158a095659a7cee1378246a03e` |
| Fusion 36 | 184 vs deletion 178 (+6/−0) and fused38 188. Failed 186-pass floor; two new inversions (`eval_seen-013`, `eval_unseen_combo-015`), one new inadequate required clarification (`eval_unseen_paraphrase-049`), one unnecessary ask (`eval_unseen_paraphrase-046`). 4,472,670,272 bytes | `fusion/next36/run.REQMFu/dev/report.json` `30931453924cf085854adacbbead226835f11a1bbb2e73bd6b1e1df04454553c` |

Engineering findings: BF16 HF merge failed parity; an unsharded FP32 retry hit the host cap; the 512 MB-sharded FP32 merge passed with maximum absolute logit error 0.000107. At 40 layers, a block straddling shards caused the first overlay to fail. At 36 layers, full HF staging exceeded the disk budget and the first lazy converter subclass lacked an explicit `model_arch`. The retry verified all 327 retained deletion tensors bit-for-bit after reindexing, and only the two intended blocks differed in fusion. No compressed artifact was release-tested.

The first live-activation probe was a read-only feasibility run: two prompts, two block skips, no measured real branch or joint skips. It used arm-specific greedy continuations, so post-divergence margins are not paired at a common prefix. It is not selection evidence; saved result `activation-probe/rank_result.json`, SHA-256 `c3638cd570f60f9d0b5f85c651a47c5fae354be11e8c67cfeb6713ec9b19e139`.

The forced-prefix follow-up completed on the RTX 4070 in 12.6 s with a sampled device peak of 5,346 MiB. It measured prefill and cached decode separately with fresh caches, screening block/attention/MLP bypasses at layers 0–3 (zero-based in fused38) on two ranking and two check prompts, three continuation steps per prompt. This is also feasibility only: the runner did not verify task-field token spans, and its reported joint mask applied two different forward overrides to layer 0, so the second replaced the first rather than composing distinct interventions. Do not use it to nominate a physical cut or claim a speedup. Same report path, new SHA-256 `df045e15a0919b32944a0236b10e3c64d18eda418b8218e582f56dae5bc2d290`.

### Decision-aligned bypass screen

The corrected screen used one row per tool from each of the two audited splits (9 ranking, 9 check). It verified the serving token prefix, located JSON field values by tokenizer offsets, and scored the same forced assistant tokens with a fresh cache per arm. It screened 7 fused38 positions (4, 10, 11, 16, 24, 31, 36; zero-based) × 3 modes, measured all three joint combinations of the best three whole-block skips on ranking, and rechecked the best joint mask plus one single per mode on check. The ranking key was maximum critical-field NLL increase (trim, cut_out, scale, clarify), then mean field NLL increase. An increase is worse.

| Check mask (fused38 coordinates) | Worst critical-field increase (nats/token) | Field | Mean field change |
|---|---:|---|---:|
| Block 31 | +0.0242 | clarify `missing` | −0.0113 |
| Attention 4 | +0.1559 | clarify `tool` | +0.0032 |
| MLP 16 | +0.0014 | trim `tool` | −0.0051 |
| Blocks 16 and 31 | +0.0264 | cut_out `start` | −0.0458 |

The joint mask had a worse critical-field increase on ranking (+0.0977), and it is exactly the mask already tested as physical 36-layer deletion (178/200, three inversions). Fitting its successors improved the score to 184/200 with two inversions; the small check split does not override either failure. The two distinct hypotheses still worth isolating are removing block 31 alone (a 37-layer candidate) and removing only the MLP at 16; neither has a generated verdict. No fit, physical export or release run was performed here. The bypasses preserve attention cache updates, so probe timing cannot establish a deployment speedup. Baseline median prefill was 53.55 ms, and median cached decode was 12.22 ms/token across the 9 check rows; measured separately, not a combined latency.

Saved `activation-probe/aligned.0w4eLw/report.json`, SHA-256 `f2546fdc5561c1ffbb213846b75ea735287caa9a924191870554abfd855e65f3`; bounded run 139.6 s, sampled GPU peak 5,679 MiB. Runner `activation-probe/aligned.py` SHA-256 `f6334849fbce2d93c8657d1b2019c4ea21744e56f660e47cc1e8e835fe9e4db3`; probe module SHA-256 `0111290fd38c0997940d02334e1338f4c067f6ef3760c50fe9b9e38c48cfbe0e`.
