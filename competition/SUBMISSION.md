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

We post-trained Ministral 3 8B with a Halo LoRA to turn a plain-text part specification into build123d Python that
builds the exact solid. The output is editable parametric CAD with named dimensions, not a mesh. The training data
comes from a procedural generator (`competition/cad/`) whose references are checked by a sandboxed geometric grader.
We added ToolACE tool-call rows, UltraChat and GSM8K-train answers written by the base model itself, so tool calling
and math stay at base level. Everything is in `competition/`, and Halo's own code is unchanged.

## Result

On `eval_final_600`, pass@1 (the generated code builds the reference solid within 0.01 mm) goes from 0.06% for the
base model to 36.39% for the shipped adapter. That is 3 seeds pooled, 1,800 attempts per model, on vLLM 0.32.0 at
temperature 0.7 and top_p 0.95, with one H200 for training at seed 42.

| Measurement | Base | Shipped adapter |
|---|---|---|
| `final`: held-out variants of trained families | 0.11% | 48.78% |
| `final_unseen`: 3 held-out families | 0.00% | 24.00% |
| `final_blind`: a new family, scored after the checkpoint was chosen | 0.00% | 0.00% |
| Mean grade on `eval_final_600` | 0.0078 | 0.4586 |
| Independent retrain of the same recipe, `eval_final_600` | — | 30.61% |

## How to reproduce

```bash
halo launch sft competition/configs/cad-sft-ministral3-8b-lora-v3b.yaml -n 1 --report_to=none
```

The run needs 1 H200 and takes 44 minutes for the 2 epochs. The shipped adapter is `checkpoint-1267`, the epoch-1
save.

Score a model with:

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

- Base model: Ministral 3 8B Instruct.
- Datasets: UltraChat 200k, ToolACE and GSM8K train (revisions in the writeup).
- CAD library: build123d 0.14.

No one else's training code or recipe is reused.

## Limits

- A blind new part family scores 0% on every seed.
- One held-out family and four of eleven held-out variants stay at 0%.
- Spec text is templated per family, and hand-written specs were not benchmarked.
- A retrain of the same recipe scored 30.61%: GPU training is not bitwise deterministic.
- The general screen is small and ran on one seed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sybeeria, 2026-12-07
