# Text-to-CAD on Halo

The model turns an English mechanical-part specification into a fenced build123d
program that assigns one solid to `result`. The grader runs the candidate in a sandbox,
aligns the solids by translation, and checks their geometry. Pass@1 is the primary metric.
See the [generator and grader reference](../cad/README.md) for the split definitions and tolerances.
Use the [training system message](../cad/prompt.py) with B1. The library examples and axis
conventions matter for generation. The evaluator and editor include them automatically.
The static build provides the original bracket request in `gallery/b1-messages.json`.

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

To draw new items, repeat the fresh command with another seed. To reproduce the
training file byte for byte, use the accepted math responses from the actual run.
In the Hopper image, keep the same `CAD_DIR` and run

```bash
curl -fsSL https://huggingface.co/datasets/sybeeria/halo-cad-sft/resolve/745840dda49620cd04cd4667ba0d75ae2f46b3c7/v3/distill.json -o "$CAD_DIR/distill.json"
echo "a6d059771d180cdc2e4a9adf21ce27b335be5bad150eaba3362ce5d0ea035554  $CAD_DIR/distill.json" | sha256sum --check
python -m competition.sft.render --train-data "$CAD_DIR/train.jsonl" \
  --distill-data "$CAD_DIR/distill.json" --out "$CAD_DIR/train_messages.jsonl"
echo "6605a651e727592fc7153055ffca7617608c2b86322e32489dcc93fc7bd244a1  $CAD_DIR/train_messages.jsonl" | sha256sum --check
```

For a new draw of math answers, use
`modal run competition/venue/cad_app.py --mode distill --seed 42 --out "$CAD_DIR/new-distill.json"`.
New sampling can change the response text and the rendered file.

## Composition experiment

With the same CAD environment and training set, run

```bash
python -m competition.cad.compose --train "$CAD_DIR/train.jsonl" --out "$CAD_DIR/composed.jsonl" --validate
python -m competition.cad.holdout "$CAD_DIR/independent.jsonl"
```

Compare both hashes to the [frozen protocol](../results/challenger/protocol.json). Render as above
with `composed.jsonl` and the archived distillation file to a separate output. The composed render
has SHA-256 `5c2319446eab751e9126afa1b13a2c5c74baf6b154dcf41594dc651779f24478`.
Train with `competition/configs/cad-sft-ministral3-8b-lora-compose.yaml` in place of v3b.
Compare only step 1,267 on the development file at seed 1. The paired check reads the
JSON bundle produced by the Modal evaluation wrapper. Use the independent set only after selection.

```bash
python -m competition.eval.paired --dev competition/results/challenger/dev.json
python -m competition.eval.paired
```

The second command compares both archived system-prompt baselines with B1. The
historical TSV contains a category, ordered sample SHA-256 and per-item correctness bits.
The later baseline includes replies. Only aggregate counts survive from the original
screen without a system message. [Edit probe and reproduction](../results/editability.md).

## Anonymous release checks

These optional Modal jobs use the same public images with empty caches, no Hub
token and no training volume. Each invocation starts a paid H200. The evaluation
command comes directly from the manifest. The two-step smoke test checks the
training command and adapter save. A full training run is still needed to obtain B1.

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06
OUT=$(mktemp -d)
for seed in 1 2 3; do
  for mode in base adapter; do
    modal run competition/venue/rehearse.py --mode "$mode" --seed "$seed" --out "$OUT/$mode-$seed.json"
  done
done
modal run competition/venue/rehearse.py --mode train --out "$OUT/train-1.json"
```

## Workbench and gallery

For a private workbench, run the first command below and open `http://127.0.0.1:8741/editor/`.
It binds to loopback. The archived examples, numeric edits, inspection and STEP exports use isolated Modal
CPU workers. Use the second command instead for fresh H200 generation and one optional correction.
Both assume the Modal CLI is authenticated and a v2 volume named `halo-hf-cache` exists.
The launcher uses `uv` and installs its pinned Python dependencies outside the checkout.

```bash
bash competition/demo/preview.sh
bash competition/demo/preview.sh --live
```

The workbench accepts descriptions and numeric controls. Original programs stay in temporary
server sessions. Changing a value rebuilds the source, mesh and STEP on CPU. The inspection panel
compares only recognized dimensions. The browser cannot check every feature. Review a generated
program before running it and verify the exported geometry independently.

The [supplementary study](../results/study/README.md) gives the input fingerprints, external
benchmark attributions, reference-grade STEP replay and reproduction commands. All of these paths
are independent of the judge command.

To rebuild the static presentation, place the supplied gallery assets (including the walkthrough,
poster and repair proof) and `writeup.md` in `CAD_DIR`. Regenerate the bracket exports. The builder
embeds the verified mesh data and copies the evidence tables from the repository.

```bash
python -m competition.demo.bracket --out "$CAD_DIR/gallery"
uv run --script competition/demo/build_site.py --writeup "$CAD_DIR/writeup.md" \
  --gallery "$CAD_DIR/gallery" --out "$CAD_DIR/site" --embed --ui-url /editor/
bash competition/demo/preview.sh --site "$CAD_DIR/site"
```

For a standalone Space, replace `--embed --ui-url /editor/` with `--recording-only` and skip
the preview command. The recording and the 40–80 mm slider work without a running workbench.
The bracket exporter verifies each millimetre against an independent solid after STEP re-import.
The builder checks all 41 STEP hashes, programs and meshes before copying the downloads.

For a hosted build use the HTTPS UI origin as `--ui-url` after the workbench is available there.
The hosted configuration downloads pinned public snapshots at image build, verifies the adapter at
startup and requires a Modal secret named `halo-cad-demo` containing `HALO_CAD_DEMO_KEY`.
The original Gradio interface, workbench and gateway share a daily inference counter. Each generation
and each correction consumes a request. No inference is needed for numeric edits or downloads.
The workbench keeps the current candidate if a replacement loses a measurement or a previously
matched feature. This safeguard and the extra drawing checks are specific to the interactive editor.
The supplementary study retains the frozen ranking and inspection policy described in its report.
The deployment entry point is `competition/demo/modal_demo.py`. The preview commands above do not deploy it.

## Modal modes

- `distill` generates the GSM8K receipt on the pinned base.
- `render` builds the SFT JSONL and checksum on CPU. It defaults to v3b.
- `train-hub` trains the pinned Hub recipe, defaults to v3b, and saves checkpoints on `halo-hf-cache`.
- `eval` invokes the judge entry point with `--model`, `--eval-data` and `--seed`.
- `general` runs ARC-Challenge, GSM8K, BFCL and IFEval. Pass `--no-system-prompt` to omit the explicit system message.
