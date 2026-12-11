# Can a single dimension be edited?

On the same 51 held-out designs, the shipped B1 programs produced 20 correct edited solids. All 20 also passed after STEP export and reimport. Generating the right original shape accounted for most failures.

| Seed 1 archive | Original correct | Edit passes overall | Edit passes among correct originals | STEP passes among successful edits |
| --- | ---: | ---: | ---: | ---: |
| Base | 0/51 | 0/51 | Undefined | No attempts |
| Shipped B1 | 21/51 | 20/51 | 20/21 | 20/20 |
| Retrain | 18/51 | 17/51 | 17/18 | 17/17 |

B1 passed 15/33 designs from held-out variants of seen families and 5/18 unseen-family designs. The retrain passed 11/33 and 6/18 respectively. On the 17 designs both models originally got right, both passed the same 16 edits. The sample provides no evidence that either trained model is better at modifying a correct original.

Both lost the same case, `boss_plate-4fa8a74d286df02e476a`. The requested boss height and plate thickness were both 10 mm. The rule below cannot distinguish those dimensions by value, so both count as failures. All 37 attempted program edits across the two models passed. All 51 unchanged controls failed, with maximum IoU below 0.997.

## What was measured

Before inspecting replies or grades for this probe, I fixed the [protocol](editability-protocol.txt) and used it unchanged across all three seed-1 archives. The first three lexicographically sorted hash IDs per family and feature variant give 33 designs from `final` and 18 from `final_unseen`. This equally weights 17 variants across 14 families. It does not estimate the pass rate for the full 600-item mix. The [per-ID evidence](editability.json) gives the dimension, before and after values, original outcome, candidate name when matched, and geometric measurements for attempted rebuilds.

The original gate uses the archived CAD grade. A failure stays in the overall denominator. For each passing design, the requested dimension must have a unique value among its parameters and exactly one named numeric literal binding at module scope in the extracted program. The rule accepts scalar and aligned tuple assignments regardless of spelling, rejects repeated writes and requires a read. This avoids rewarding a preferred variable vocabulary or trying multiple edits until one passes. It can reject a human-editable model with coincident dimensions, expressions or nested definitions. A name alone cannot earn a pass.

The probe replaces just that literal with its value plus 2 mm. It regenerates the target from the original family recipe and changed parameter dictionary. The unedited recipe must reproduce the archived source, and the unchanged solid must fail the new target as a wrong shape. The edited reply runs in the CAD sandbox. The [standard grader](../cad/README.md) checks one valid solid, IoU ≥ 0.9999, bounding extents within 0.01 mm and sampled bidirectional boundary distance ≤ 0.02 mm after translation. For each pass a separate limited process exports the BREP to STEP and reimports it. The same geometric checks run on that result. STEP transfer checks shape preservation. The editable source remains the Python program.

The original prompts did not require editable code. This one-seed pilot measures one specified edit per design. It does not test arbitrary feature edits, repeated edits, native parametric history in another CAD package or manufacturing suitability. The three runs share prompts, and each model's conditional denominator can contain different designs.

## Reproduce

Use the CAD environment from [the CAD guide](../cad/README.md), with the trusted [v3 eval file](https://huggingface.co/datasets/sybeeria/halo-cad-eval/resolve/9dbe2d698316e9e2ad4e5e7f0458ea401c79e09a/v3/eval_final_600.jsonl) saved at `/tmp/eval_final_600.jsonl`. The CLI verifies the file SHA-256, seed, single reply count and ordered IDs against each archive. From the repository root run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m competition.eval.editability \
  --items /tmp/eval_final_600.jsonl --out /tmp/editability.json
python -B -m pytest -q competition/tests/test_editability.py
```

This replay ran locally on macOS arm64 with CPython 3.13.12, build123d 0.14.0 and cadquery-ocp-novtk 8.0.1.1.0. No new model inference was run.
