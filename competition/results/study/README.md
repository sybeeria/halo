# What happens after the first solid?

The [judge evaluation](../../venue/CAD.md#judge-evaluation) still scores a single answer per prompt. These supplementary tests use the same B1 weights. The [CADForge-8B report](https://huggingface.co/spaces/PratikBuilds/cadforge-8b) motivated the pairing of the two public datasets and the multi-candidate comparison. We built our own sampler, inspector and repair policy. The edit replay uses the original saved answers. The workshop and external study use new generations.

## Can a correct part survive a design change?

We applied the [pilot rule](../editability-protocol.txt) to every archived design, keeping all three seeds. The [editor protocol](EDITOR.txt) requires a unique binding, an actual workbench edit of 2 mm, a strict pass for the revised program, two usable mesh and STEP exports and a strict pass for **each re-imported STEP** against its own target. This last comparison is stronger than the interactive dimensions and volume check. All 600 unchanged controls failed against the changed target.

| Model | Correct original | Correct original with one eligible control | Both exports pass / all requests | Passes by seed |
| --- | ---: | ---: | ---: | --- |
| Base | 1 | 0 | 0/1,800 | 0, 0, 0 |
| B1 | 655 | 624 | 624/1,800 | 211, 207, 206 |
| Independent retrain | 551 | 522 | 522/1,800 | 176, 168, 178 |

The original is the bottleneck. B1 passed the whole path for 34.67% of attempts and 95.27% of its correct originals. Thirty-one originals had ambiguous dimensions under this rule. We made no substitution. There were 238 different designs with at least one B1 success and 181 with all three. The [51-design pilot](../editability.json) is a subset. The replay exercises the Python functions behind the controls and the Linux export worker. Identical jobs share execution. [Per-case results](editor.json) include each target dimension, outcome and successful STEP digests. A fresh STEP header can change the byte digest. Compare geometry and outcomes across runs.

## What transfers to new requests?

The [study protocol](PROTOCOL.md) fixes the cohorts, policies and scoring. [Input fingerprints](inputs.json) show zero literal or numeric-masked prompt matches to our 7,500 CAD training descriptions. That check cannot exclude geometric overlap or earlier exposure during pretraining.

These are 40 newly written, synthetic workshop requests, eight in each group. Each had three attempts. A strict pass requires one valid solid, aligned IoU ≥ 0.9999, extent errors ≤ 0.01 mm and maximum sampled boundary deviation ≤ 0.02 mm. We allow translation only.

| B1 first candidate | Seed 1 | Seed 2 | Seed 3 | Designs solved at least once |
| --- | ---: | ---: | ---: | ---: |
| Cable management | 0 | 0 | 0 | 0/8 |
| Electronics enclosures | 1 | 1 | 2 | 2/8 |
| Motor mounting plates | 2 | 2 | 1 | 2/8 |
| Parametric spacers | 2 | 2 | 2 | 2/8 |
| Sensor brackets | 0 | 0 | 0 | 0/8 |
| Total | 5 | 5 | 5 | 6/40 |

Base scored zero at each seed. The B1 gain was 12.50 percentage points with a paired 95% bootstrap interval of 3.33 to 23.33 points. We compute percentiles using the exact distribution of resampled prompt differences, preserving the three seeds together. The 40 designs came from selected families. This interval does not establish performance on arbitrary engineering work.

Ten revised requests were generated from scratch using their complete changed descriptions. “Both” requires the parent and revision to pass on the same seed. The five separate underspecified requests elicited fenced programs for all 15 attempts per model. The system asks for a program. These replies were left unscored.

## Does feedback help?

Rows count outcomes for the same requests. “Rank” uses the closed-solid test, measured discrepancies, unused numeric names and matching checks, in that order. Ties keep the earlier candidate. A repair is conditional and replaces the chosen answer only on a strict improvement in this ranking. Neither ranking nor correction sees a reference. “Programs” counts workshop candidates including rejected attempts under that policy. Multiple policies reuse the same candidates.

| Model | Policy | Programs | Closed /120 | Strict /120 | Revised /30 | Both /30 | CADBench /105 | Text2CAD /105 | L1 strict /33 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | First | 120 | 15 | 0 | 0 | 0 | 2 | 10 | 1 |
| Base | Rank 2 | 240 | 22 | 1 | 0 | 0 | 3 | 15 | 1 |
| Base | First + repair | 225 | 22 | 2 | 1 | 0 | 3 | 14 | 2 |
| Base | Rank 4 | 480 | 38 | 1 | 1 | 0 | 4 | 24 | 4 |
| Base | Rank 5 | 600 | 44 | 1 | 1 | 0 | 4 | 27 | 4 |
| Base | Rank 4 + repair | 563 | 41 | 1 | 2 | 0 | 5 | 25 | 5 |
| B1 | First | 120 | 82 | 15 | 9 | 5 | 58 | 57 | 10 |
| B1 | Rank 2 | 240 | 97 | 16 | 9 | 6 | 73 | 67 | 10 |
| B1 | First + repair | 176 | 88 | 18 | 9 | 6 | 61 | 58 | 10 |
| B1 | Rank 4 | 480 | 102 | 16 | 9 | 6 | 87 | 71 | 10 |
| B1 | Rank 5 | 600 | 102 | 16 | 9 | 6 | 92 | 72 | 10 |
| B1 | Rank 4 + repair | 512 | 104 | 18 | 9 | 6 | 87 | 71 | 10 |

B1 tried 56 first-candidate repairs on the workshop set, retained 18 and gained three strict passes. The difference against first was +2.50 points (95% interval 0 to 6.67). Compared with ranking two, the same maximum of two candidates gave +1.67 points (0 to 5.00). We cannot establish a reliable repair advantage. Ranking four plus repair achieved the same strict count for 512 candidates. Different prompts consume different token budgets, so equal caps do not imply equal cost.

**External endpoints.** [CADBench and Text2CAD-Bench](../../eval/external.md) each contribute 35 independently stratified descriptions at three seeds. We count one closed valid solid of positive volume. Shape fidelity is unknown on these endpoints. The L1 column separately reuses eleven Text2CAD descriptions with independent reconstructions. Three L1 prompts were ambiguous and excluded from strict grading. These are local measures. Neither benchmark's official score can be inferred.

**Checks can miss a wrong shape.** On the fresh B1 first candidates with strict targets, the checker warned on 21 of 98 wrong solids (one measured discrepancy and 20 unread names) and 0 of 34 correct solids. On [30 paired controls](controls.json) the dimensional checks caught 10 wrong bodies and flagged zero correct bodies. On the [original 1,800 B1 replies](warnings.json), the build status agreed with every archived validity label. Only 306 of 1,466 valid solids had any dimensional measurement. There were zero measured discrepancies. Unread names flagged 129 of 811 wrong shapes and 13 of 655 correct ones. See [coverage](coverage.json). The workbench adds support for more drawing callouts after the freeze. The study keeps the original selector.

## Evidence and reproduction

[Summary and intervals](summary.json) · [Policy outcomes](trials.csv) · [Candidate records](candidates.jsonl) · [Receipts](receipts.json)

The 4,141 candidate records identify each generation by model, prompt, seed, position and reply hash. They include the selection rank and, when available, reference grade. The 4,350 policy rows include reused candidates and unscored probes. Neither row count represents independent designs. The receipts cover model identity, completion stops, timings and input and selection hashes. Raw model replies from this supplemental run remain outside the submission. A fresh run may sample different code.

Run from the checkout root using Python 3.12 with `build123d==0.14.0` and `modal==1.7.0`. Use the [data regeneration commands](../../venue/CAD.md#data-regeneration) for `CAD_DIR`. The following input checks run locally. The original audit fingerprint includes derived kernel statistics. The portable fingerprint omits only these unused statistics, which can vary in the last decimal places. Both require identical prompt text and reference source.

```bash
STUDY="$(mktemp -d)"
python -m competition.eval.external --out "$STUDY"
python -m competition.cad.shop "$STUDY/shop.jsonl" --changes "$STUDY/changes.jsonl" --underspecified "$STUDY/underspecified.jsonl"
python -m competition.eval.physical "$STUDY/text2cad_bench.jsonl" --out "$STUDY/audit.jsonl"
python -m competition.eval.study "$STUDY" "$CAD_DIR/train.jsonl"
```

The following optional experiments use a configured Modal workspace with a v2 volume named `halo-hf-cache`. The first three commands after the export use isolated CPU workers. The study then uses an H200 for generation and CPU workers for inspection and grading. Use a fresh directory for a new experiment. The runner reuses existing phase files under `run` for interrupted jobs.

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06
python -m competition.venue.editor_trial "$CAD_DIR" "$STUDY/editor.json"
python -m competition.eval.inspection_trial "$STUDY/controls.json"
python -m competition.eval.warnings "$CAD_DIR" "$STUDY/archived"
modal run -m competition.venue.study --data "$STUDY" --output "$STUDY/run"
python -m competition.eval.study_report "$STUDY" "$STUDY/report"
```

The report verifies requests, ordered reply identities, stop counts, pinned models, selection hashes, reference coverage and denominators. It aborts on inconsistent records. Review the fresh report beside the files here. The judge evaluation has no dependency on this supplemental infrastructure.
