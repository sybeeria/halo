# Text-to-CAD on Halo

The model turns an English mechanical-part specification into a fenced build123d
program that assigns one solid to `result`. The grader runs the candidate in a sandbox,
aligns the solids by translation, and checks their geometry. Pass@1 is the primary metric.
See the [generator and grader reference](../cad/README.md) for the split definitions and tolerances.

## Judge evaluation

Run from the checkout root in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.
For each seed, invoke the same command with the pinned base and shipped adapter.

```bash
BASE=mistralai/Ministral-3-8B-Instruct-2512-BF16@fb3313d27dd71163eb24636a1845883489b542f2
ADAPTER=sybeeria/halo-cad-ministral3-8b-lora@1f0f0c54ced318eb021be5c35f878bbd27689a1f
EVAL=hf://datasets/sybeeria/halo-cad-eval@9dbe2d698316e9e2ad4e5e7f0458ea401c79e09a/v3/eval_final_600.jsonl
for MODEL in "$BASE" "$ADAPTER"; do
  for SEED in 1 2 3; do
    bash competition/eval/eval.sh --model "$MODEL" --base-model "$BASE" --eval-data "$EVAL" --seed "$SEED"
  done
done
```

The evaluator bootstraps the pinned CAD runtime and grades the first reference against
itself before vLLM starts. It aborts on a self-check failure. It keeps `final` and
`final_unseen` separate in the report. Each run writes `report.json`, `completions.jsonl`
and `grades.json` to a new seed-named temp directory unless you pass `--out`.

## Training

Run in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The v3b recipe pins the 10,130-row
Hub training render, base revision and training seed 42. It trains for two epochs at a
cosine learning rate of 5e-5. The shipped LoRA is `checkpoint-1267`, the epoch-1 save.

```bash
halo launch sft competition/configs/cad-sft-ministral3-8b-lora-v3b.yaml -n 1 --report_to=none
```

## Data regeneration

Use build123d 0.14.0 or the pinned Linux runtime in the [CAD reference](../cad/README.md).
The frozen eval file concatenates `final` and `final_unseen` in that order.

```bash
CAD_DIR="$(mktemp -d)"
python -m competition.cad.generate --seed 2026120901 --split train --n 7500 --out "$CAD_DIR/train.jsonl"
while read -r SPLIT SEED COUNT; do
  python -m competition.cad.generate --seed "$SEED" --split "$SPLIT" --n "$COUNT" \
    --out "$CAD_DIR/$SPLIT.jsonl" --dedupe-against "$CAD_DIR/train.jsonl"
done <<'SPLITS'
dev 2026120902 300
final 2026120903 300
final_unseen 2026120904 300
final_blind 2026120905 200
fresh 3817 200
SPLITS
cat "$CAD_DIR/final.jsonl" "$CAD_DIR/final_unseen.jsonl" > "$CAD_DIR/eval_final_600.jsonl"
```

For a new fresh set, rerun `--split fresh` with another seed. To render the training mix,
generate a new GSM8K receipt as below or supply the archived `distill.json` for byte-for-byte
replay. The render adds pinned UltraChat and ToolACE plus 1,000 accepted GSM8K replies.

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run competition/venue/cad_app.py --mode distill --seed 42 --out "$CAD_DIR/distill.json"
modal run competition/venue/cad_app.py --mode render --train-data "$CAD_DIR/train.jsonl" \
  --distill-data "$CAD_DIR/distill.json" --out "$CAD_DIR/train_messages.jsonl"
```

## Modal modes

- `distill` generates the GSM8K receipt on the pinned base.
- `render` builds the SFT JSONL and checksum on CPU. It defaults to v3b.
- `train-hub` trains the pinned Hub recipe, defaults to v3b, and saves checkpoints on `halo-hf-cache`.
- `eval` invokes the judge entry point with `--model`, `--eval-data` and `--seed`.
- `general` runs ARC-Challenge, GSM8K, BFCL and IFEval. Pass `--no-system-prompt` to omit the explicit system message.
