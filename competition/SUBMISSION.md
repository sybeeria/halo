# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @sybeeria
- Branch of the public fork that holds the final code: work

## What changed and why

We trained a Ministral 3 8B LoRA with Halo’s stock trainer to write editable build123d programs from part
descriptions. We built a CAD generator and an isolated grader to compare actual solids with procedural
references. To preserve general skills, we included ToolACE, UltraChat and base-generated answers to
GSM8K training questions.

## Result

The anonymous rerun on 600 designs at three seeds gave **655/1,800 passes (36.39%)** for B1 and **1/1,800 (0.06%)**
for the base. We sampled at temperature 0.7 and top-p 0.95 on one H200. The original totals were identical.
A separate retrain passed 551/1,800 (30.61%). The grader requires one valid solid after centre alignment,
IoU ≥ 0.9999, extent errors ≤ 0.01 mm and sampled bidirectional boundary deviation ≤ 0.02 mm.

On the original archive, **624/1,800** B1 attempts passed a 2 mm dimension edit and strict comparison
of both re-imported STEP files with their respective targets. Edits run on CPU without further inference.

On 40 new synthetic workshop requests, B1 passed 15/120 first attempts versus 0/120 for base.
One conditional repair gave B1 18/120.

[Launch post on X](https://x.com/sybeeriahaha/status/2132374345247056026) ·
[Writeup and downloadable parts](https://huggingface.co/spaces/sybeeria/halo-cad) ·
[Recorded repair and edit](https://huggingface.co/spaces/sybeeria/halo-cad/resolve/main/gallery/halo-cad-demo.mp4) · [Rerun evidence](results/release/README.md)

## How to reproduce

```bash
halo launch sft competition/configs/cad-sft-ministral3-8b-lora-v3b.yaml -n 1 --report_to=none
```

Training took 44 minutes on one H200. Use `checkpoint-1267`, saved after the first of two epochs.

To score a model, run

```bash
bash competition/eval/eval.sh --model "$MODEL" \
  --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16@fb3313d27dd71163eb24636a1845883489b542f2 \
  --eval-data hf://datasets/sybeeria/halo-cad-eval@9dbe2d698316e9e2ad4e5e7f0458ea401c79e09a/v3/eval_final_600.jsonl \
  --seed "$SEED"
```

Run it in `halo:vllm-0.32.0-1.3.0`, for seeds 1, 2 and 3, with `MODEL` set to
`mistralai/Ministral-3-8B-Instruct-2512-BF16@fb3313d27dd71163eb24636a1845883489b542f2` for the baseline and to
`sybeeria/halo-cad-ministral3-8b-lora@1f0f0c54ced318eb021be5c35f878bbd27689a1f` for the adapter.

## What it builds on

[CADForge](https://huggingface.co/spaces/PratikBuilds/cadforge-8b) inspired the benchmark pairing and
candidate comparison in our [supplementary study](results/study/README.md). We measured build validity on
descriptions from [CADBench](https://huggingface.co/datasets/FreedomIntelligence/CADBench/tree/62ab9da214eb305d41229a69c91df75b9d4f543e)
and [Text2CAD-Bench](https://huggingface.co/datasets/AICAD/Text2CAD-Bench/tree/76428d5fe6efc3daa4ed93d4e8a3e5b8e32939c0).

## Limits

The [reproduction guide](venue/CAD.md) covers the training sources and grader. Evaluation needs network
access to download the public data, weights and pinned CAD packages into an isolated directory.
First-seed results on the headline designs were visible during the original selection. B1 scored zero on
each seed of the blind bearing-housing set. The composition challenger did not clear the development
gate. B1 passed 3/36 on the separately frozen six-family assessment after selection.
General screens used small samples at one seed. Without a system message, ARC-Challenge fell from
90% to 84%. Only aggregate counts survive for the four screens in that setting.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sybeeria, 2026-12-07
