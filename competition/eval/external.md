# External CAD prompt samples

Run from the checkout root with Python 3.12. The loader reads two public files anonymously, verifies their SHA-256 digests and writes UTF-8 JSONL outside the checkout. Keep the same files across models and decoding seeds. Only `spec` is model input from these records.

```sh
python competition/eval/external.py --out /tmp/halo-external
shasum -a 256 /tmp/halo-external/*.jsonl
```

| Output | Prompts | SHA-256 |
| --- | ---: | --- |
| cadbench.jsonl | 35 | `dfd2a477087507cc4d8348a3302a6d2293dda141719a1ecd4dda4547b7b5ce57` |
| text2cad_bench.jsonl | 35 | `ad071794b4186c99cb702c2fe4ccedde944b4265f269c2864e74f22cb4935793` |

## Scope

These are independent samples for a build123d validity check. The one-solid requirement belongs to this check. Neither source supplies solid-count labels, reference volumes or public STEP targets in the linked files. A valid object can have the wrong geometry. [CADBench](https://arxiv.org/html/2412.14203v1#S4) grades Blender scripts and rendered objects. [Text2CAD-Bench](https://arxiv.org/html/2605.18430v1#S3) uses CadQuery, including a 60-second invalidity test and comparisons against reference geometry. This check cannot reproduce either official score. The [CADForge-8B writeup](https://huggingface.co/spaces/PratikBuilds/cadforge-8b) describes a local 35-prompt evaluation per source. Their [loader](https://github.com/PratikCreates/halo/blob/be31dff79f3e2bcdbb7e4fc0ba1777577aa04884/cadforge/benchmarks.py) uses the beginning of each file. The cohorts here follow the independent, stratified design below.

## Selection

Within each stratum, rank source IDs by ascending SHA-256 of the UTF-8 string `halo-cad-v1:{family}:{source_id}`, breaking ties by source ID. Take the first eligible IDs up to the quota. The quotas preserve the source proportions before eligibility filtering. Eligibility was assessed from prompt text before model evaluation. The loader records the exclusions by reason. No prompt was truncated, translated or rewritten. No replies, visual criteria or reference code enter selection.

- [FreedomIntelligence, CADBench](https://huggingface.co/datasets/FreedomIntelligence/CADBench/tree/62ab9da214eb305d41229a69c91df75b9d4f543e), [Du et al.](https://arxiv.org/abs/2412.14203), [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The 700 distinct IDs have 500 Simulative and 200 Wild instructions. Retain 25 and 10 respectively using `instruction`. The first 62 and 14 ranked records suffice. Among those 76, exclude 11 sets or scenes, 10 comparisons, 5 requests for prose or graphics, 13 requests with moving or removable pieces, and 2 animation or Blender-specific requests. The first eight UUID characters used for these annotations are unique in this snapshot. Eligibility allows a static connected depiction of an object, even if its real counterpart has multiple pieces. Several requests are subjective or lack dimensions. The remaining 624 records fall beyond the sampling cutoffs.
- [AICAD, Text2CAD-Bench preview](https://huggingface.co/datasets/AICAD/Text2CAD-Bench/tree/76428d5fe6efc3daa4ed93d4e8a3e5b8e32939c0), [Wang et al.](https://arxiv.org/abs/2605.18430), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Decode the CSV as GBK and use `geo_prompt_en` only. The 151 rows represent 150 IDs across L1/L2/L3 (60/60/30). There is no L4 in this release. For two wordings of L2_40 retain the lexicographically smaller geometric text, independent of file order. L2_40 falls outside the sample. Exclude three disjoint designs, two with line contact only and one surface without thickness. Retain 14/14/7. The procedural prompt is omitted to avoid counting each design twice. The loader adds identifiers and strata to both sources. The 70 selected descriptions are distinct.

## Input checksums

| Pinned source file | SHA-256 |
| --- | --- |
| [CADBench.jsonl](https://huggingface.co/datasets/FreedomIntelligence/CADBench/resolve/62ab9da214eb305d41229a69c91df75b9d4f543e/CADBench.jsonl) | `1660ff5d8b9131c14d589cc0bb2be856ce7a105719dd89d14af90853e223a02c` |
| [release.csv](https://huggingface.co/datasets/AICAD/Text2CAD-Bench/resolve/76428d5fe6efc3daa4ed93d4e8a3e5b8e32939c0/release.csv) | `e5e1d5102417e5902bd79bfd6e86af5c210b52d82fca7752b877104dcaad4875` |
