# CAD post-training on Modal

Use the authenticated `sybeeria` profile and the existing `halo-hf-cache` volume. Commands below run from the Halo checkout root. They use one H200 per stage. The smoke runs the training and evaluation calls in sequence.

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06

# Two optimizer steps on the first 16 CAD rows, merge, score five held-out rows.
# Pass a five-row JSONL file as SMOKE_ITEMS.
modal run competition/venue/cad_app.py --mode smoke \
  --train-data ../data/cad/train.jsonl --eval-data "$SMOKE_ITEMS" --out /tmp/cad-smoke.json

# Base model dev eval.
modal run competition/venue/cad_app.py --mode eval \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --eval-data ../data/cad/dev.jsonl --seed 42 --out /tmp/cad-dev.json
```

`--mode smoke-train` saves the step-2 adapter and merged model on the volume. Resume with
`--mode eval --model <merged-volume-path> --base-model <base-hub-id>`.
`--mode train --config <filename-in-competition/configs> --train-data <local-CAD-JSONL>`
runs the Stage A recipe, which renders `messages` via the shared CAD prompt and saves the adapter
under `/mnt/halo-hf/cad-runs`. For training outside Modal, set `dataset` in a copy of the YAML to a path or Hub spec
with rendered `messages` rows.

## Judge recipe

Render the frozen CAD rows and the 664 pilot UltraChat conversations from the Halo checkout root.
The renderer checks the 4096-token limit, writes one JSONL ordered CAD then UltraChat, and writes
its SHA-256 sidecar. The general turns have a fixed system prompt. The pilot's date is used only
to reproduce its length filter.

```bash
python -m competition.sft.render --train-data "$CAD_TRAIN_JSONL" --out "$OUTPUT/train_messages.jsonl"
# The same renderer in the stock Halo training image, on Modal CPU.
modal run competition/venue/cad_app.py --mode render --train-data "$CAD_TRAIN_JSONL" \
  --out "$OUTPUT/train_messages.jsonl"
```

Upload the JSONL as a new versioned file in the dataset repo and set the Hub config's `dataset`
to `hf://datasets/org/repo@<40-character commit>/version/train_messages.jsonl`. Halo 1.3.0 passes
the file URL to its JSON builder. The recipe retains both epoch checkpoints.

```bash
halo launch sft competition/configs/cad-sft-ministral3-8b-lora-hub.yaml -n 1 --report_to=none
modal run competition/venue/cad_app.py --mode train-hub --out "$OUTPUT/train-hub.json"
```

On Modal, the training subprocess reads the private dataset with the `halo-hf` secret and saves
checkpoints in a new directory under `/mnt/halo-hf/cad-runs`. Use `--max-steps 2` for a rehearsal
with a disposable checkpoint. The judges download the public dataset without a secret. Set
`HALO_CAD_MODAL_APP=halo-cad-repro` when rehearsing alongside a live `halo-cad` job.

## Competition eval

The competition base commit uses Halo 1.3.0. Run the evaluator in the official serving image
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with the checkout mounted. The
`finetune.eval_command` field in the manifest takes a single command. Substitute the actual
model, published dataset, and seed for the variables in this command.

```bash
bash competition/eval/eval.sh --model "$MODEL" --base-model mistralai/Ministral-3-8B-Instruct-2512-BF16 --eval-data "$EVAL_DATA" --seed "$SEED"
```

The command starts vLLM on loopback and tears it down after decoding. Both model arguments accept
Hub `repo@revision` pins. Managed serving resolves Hub revisions to commit SHAs and passes those
SHAs to vLLM, or uses a pinned local snapshot for a Hub LoRA adapter. The report records the
served model, loaded base, tokenizer, and explicit chat-template SHA-256. Local checkpoints are
identified by a digest of their directory contents. A merged checkpoint can use the base
tokenizer and template via `--base-model`. The 4096-token window selects the same HF model
loading route for both Ministral checkpoints.

For an external vLLM server, launch with `VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1` and the managed
command's launch settings. Set `CAD_VLLM_BASE_URL` to its OpenAI-compatible `/v1` endpoint and set
`CAD_VLLM_API_KEY` if needed. The evaluator checks `/v1/models` for the model ID or the
`--server-model` alias. An alias must expose the expected checkpoint as its model root. For a
pinned external checkpoint, serve the Hugging Face snapshot path so the model root exposes the
commit. The external report records the endpoint's model card and leaves the template digest
empty because the OpenAI API does not expose it.

Pass a local JSONL or `hf://datasets/org/repo@<40-character commit>/path.jsonl`. The evaluator rejects
unpinned Hub sources. The combined final file preserves each row's `split`, so the report still shows
`final` and `final_unseen` separately. Export `HF_TOKEN` to read private eval data. Modal uses `halo-hf`
for this read. The evaluator writes `report.json`,
`completions.jsonl`, and `grades.json` under `--out` (default `cad-eval`). It uses a subprocess for
CAD runtime bootstrapping and passes that runtime's Python and shared library paths only to the grader.

## CAD runtime archive

In the serving image, run `bash competition/cad/build_bundle.sh OUTPUT.tar.gz`. It collects the
hash-pinned Linux packages and adds `LICENSES/NOTICE`, OCCT license texts and the Ubuntu copyright
files. Review the native libraries' redistribution terms before publishing the archive.

Set `CAD_BUNDLE_URL` to an immutable artifact URL and `CAD_BUNDLE_SHA256` to the archive digest.
The bootstrap tries the verified bundle first. When the download fails, it installs the pinned
upstream wheels and debs. A downloaded archive with an incorrect digest stops the run. Set both
variables to empty strings to go directly to the upstream packages.

## General screen

```bash
modal run competition/venue/cad_app.py --mode general --model "$MODEL" --base-model "$BASE" \
  --seed 1 --out "$OUTPUT/general.json"
```

The standalone equivalent is `python competition/eval/general_screen.py --model "$MODEL"
--base-model "$BASE" --seed 1 --out "$OUTPUT/general"`. It requires PyArrow 24.0.0 for two pinned
Parquet files. The Modal general screen image installs it. One invocation scores ARC-Challenge,
GSM8K, BFCL v3 single calls, and IFEval. It enables the Mistral tool parser for the general screen.
Category reports include accuracy and binomial standard error. ARC formatting errors are tracked
independently of answer correctness. IFEval counts a prompt as passed only if every selected
check passes. The report includes the exact dataset revisions and ordered sample hashes.

## Gate M on one H200

Ministral 3 8B BF16 completed two optimizer steps at seed 42 using the first 16 real CAD training
rows and the language-model projection regex. The Halo training log recorded 3.528 s for step 1
and 1.202 s for step 2, from the difference between cumulative trainer timestamps. The full
training subprocess took 202.75 s including checkpoint download, data processing, and save.
Peak sampled training memory was 23,090 MiB. Halo's PEFT merge took 50.17 s and peaked at
18,876 MiB. Memory figures come from 200 ms NVML samples.

vLLM loaded the merged model and returned five complete replies from five dev families. The real
grader found four wrong shapes and one invalid solid, for 0/5 exact passes and mean score 0.000.
Generation took 4.18 s for 71.7 replies/min in a single five-item batch, including the first
request's sampling-kernel compilation. Eval wall time was 151.13 s, including 23.59 s for the
CAD runtime, 113.78 s for vLLM startup, and 8.92 s for grading. Peak serving memory was 115,213 MiB
with the engine's 80% GPU memory target and KV cache. This gate selects the model based on the
training, merge, serving, and grading path. Qwen3-4B remains the fallback recipe.

## CAD v1 base-model dev baseline

Seed 42, 300 rows across 11 families. Pass@1 was **1/300 (0.33%)** and mean score was **0.00333**. All rows are in the dev split. vLLM returned 300 nonempty replies, including four that hit the token cap.

| Family | Items | Pass@1 | Mean score | Errors |
| --- | ---: | ---: | ---: | --- |
| boss_plate | 27 | 0.00% | 0.00000 | exception 13, import_error 8, wrong_shape 6 |
| enclosure | 27 | 0.00% | 0.00000 | exception 15, import_error 8, invalid_solid 3, wrong_shape 1 |
| flange | 28 | 0.00% | 0.00000 | exception 27, wrong_shape 1 |
| hole_plate | 27 | 0.00% | 0.00000 | exception 18, import_error 7, wrong_shape 2 |
| l_bracket | 27 | 0.00% | 0.00000 | exception 15, import_error 9, no_code 3 |
| plate | 27 | 0.00% | 0.00000 | exception 16, import_error 6, invalid_solid 1, wrong_shape 4 |
| pocket_block | 27 | 0.00% | 0.00000 | exception 18, import_error 6, no_code 1, wrong_shape 2 |
| shaft | 27 | 0.00% | 0.00000 | exception 16, import_error 7, invalid_solid 2, no_code 2 |
| slotted_plate | 28 | 0.00% | 0.00000 | exception 13, import_error 13, no_code 1, wrong_shape 1 |
| spacer | 27 | 3.70% | 0.03704 | exception 10, import_error 7, wrong_shape 9 |
| washer | 28 | 0.00% | 0.00000 | exception 24, import_error 1, no_code 3 |

Overall errors were 185 exceptions, 72 import errors, 26 wrong shapes, 10 replies without code, and six invalid solids.
A CPU rerun gave the frozen 300 replies the same outcomes. All 300 exact reference programs passed when scored in the same run.
Wall time was **197.94 s**, with 21.48 s for CAD setup, 109.26 s for serving startup, 49.48 s for generation, and 17.08 s for CAD grading. Doubling generation and grading at fixed startup projects 264.50 s for 600 items with a similar mix. Final and unseen families can have different output lengths and grading costs.

Dev items SHA-256, as serialized into the grader input: `24e765a0126e648a58f75bdd4ad0686b31cb56f3a8973d4c90add2a7c6bc8224`.

[Modal Gate M training and merge](https://modal.com/apps/sybeeria/main/ap-S4hKFH4u1cq0yIaI2mWLPG), [Modal Gate M evaluation](https://modal.com/apps/sybeeria/main/ap-IelWzdcTx4Yu4011KsKbIi), [Modal dev baseline](https://modal.com/apps/sybeeria/main/ap-MlBfCCyvmYT7MuwofevKKU).

## Checks and Modal usage

The final evaluator passed a Linux check with five exact reference replies and five replies
without code. Each exact reply was sample 1 for its item, giving pass@1 1.00, mean score 0.50,
and five `no_code` errors. The original competition data tests passed 16 with one Linux-only
skip on macOS. Ruff passed for the new Python files. The broader Halo conventions suite reported
failures before its eight-minute CPU task timeout. The macOS run of the CAD worker's tests
requires build123d on its Python path.

The five H200 app intervals, including startup and failed attempts, total at most 12 min 36 s.
At workspace list rates that is up to $1.05 for H200 time, or about $1.14 including the GPU
apps' reserved CPU and RAM. CPU-only jobs, image builds, storage, and credits are outside this
estimate. The reusable Ministral Hub cache occupies approximately 34 GiB on the Modal volume.
The smoke checkpoint was temporary. Full training and publishing remain pending.

[Linux evaluator fixture check](https://modal.com/apps/sybeeria/main/ap-yzizOQ4MRKechbHQYGCjHy),
[CPU baseline controls](https://modal.com/apps/sybeeria/main/ap-RGV2cgVdx590G7bTLJbjfX).
