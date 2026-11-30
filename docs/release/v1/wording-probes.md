# 1.0 adapter: wording probes (after release scoring)

These were run on 2026-11-30, after release scoring and before publishing, so they did not influence model selection. The released adapter served with `minicut serve` settings, `--preview --json`, on the 30-second `minicut demo` clip. Each request was run once.

Purpose: to check what `minicut --help` (the phrasebook, written for the later v4/v5 data) claims against the shipped model.

Correct (31): keep only 2 to 8 seconds · trim X to the first 10 seconds · cut X down to 5-15 seconds · give me just the first 5 seconds · cut the first 10 seconds off X · cut the first 10 seconds of X · remove 2 to 8 seconds from X · drop seconds 2 through 8 · isolate seconds 3 through 9 · cut 2 to 8 seconds out of X · cut seconds 2 to 8 out of X · remove seconds 2 to 8 out of X · delete 2 to 8 seconds from X · take 2 to 8 seconds off X · take out 2 to 8 seconds from X · cut out 2 to 8 seconds of X · drop the part from 2 to 8 seconds · remove the first 10 seconds of X · remove the last part from 20 to 30 seconds · trim X (asks for times) · join X to itself · make X 1280x720 · run X at 2x speed · speed X up by 50% · slow X to 50% speed · convert X to mkv with libx264 · extract the audio from X as mp3 · mute X · remove the audio from X · strip the audio from X · make X silent

Wrong edit, read as keep (3): snip 2 to 8 seconds out of X · snip 2 to 8 seconds from X · take 4 to 11 seconds out of X

Asked instead of editing (2): X without seconds 2 to 8 · silence X

Unsupported, asked (correctly nothing written; the question asks for a dB level MiniCut cannot apply instead of offering mute) (4): make X quiet · make X quieter · lower the volume of X · turn the sound down in X

In `train_verified_v3_repaired.jsonl`, "snip" and "without" never occur. "take … " occurs 31 times, all as cut_out, but with "off", not "out of".

All README and `minicut demo` requests were run end to end (not preview) and produced the stated files; the sources stayed byte-identical.
