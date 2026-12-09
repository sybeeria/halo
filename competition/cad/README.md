# Text-to-CAD data and grading

The model receives an English specification and returns one fenced build123d program assigning a single solid to `result`. The examples use millimetres. Each JSONL item includes the prompt text, the exact construction program, its parameters, and geometry statistics. Inference uses `build_messages` and supervised training uses `sft_messages` from `prompt.py`.

## Generate data

Install build123d 0.14.0 in a dedicated environment, or use the Halo runtime below. Run from the checkout root.

```sh
python -m competition.cad.generate --seed 2026120901 --split train --n 7500 --out /tmp/cad-v3/train.jsonl
python -m competition.cad.generate --seed 2026120902 --split dev --n 300 --out /tmp/cad-v3/dev.jsonl \
  --dedupe-against /tmp/cad-v3/train.jsonl
python -m competition.cad.generate --seed 3817 --split fresh --n 200 --out /tmp/cad-v3/fresh.jsonl \
  --dedupe-against /tmp/cad-v3/train.jsonl
```

The first 6,000 training rows retain v2 IDs and parameters. An independent stream appends the six new training variants. Feature wording uses a deterministic RNG keyed by item ID. Reference programs declare the dimensions up front and derive offsets and repeated features from them.

| Split | Seed | Rows | Purpose |
| --- | ---: | ---: | --- |
| `train` | 2026120901 | 7,500 | Supervised fine-tuning |
| `dev` | 2026120902 | 300 | Checkpoint development |
| `final` | 2026120903 | 300 | Held-out variants of seen families |
| `final_unseen` | 2026120904 | 300 | Channel, gusset and heat sink |
| `final_blind` | 2026120905 | 200 | Held-out bearing housings |
| `fresh` | 3817 | 200 | New parameter combinations of the v2 evaluation variants |

**Run model evaluation on `final_blind` only after choosing the shipped checkpoint.** Before selection, use it solely to validate generated references and calibrate the geometry grader with handcrafted programs.

The v2 evaluation splits and the recorded fresh seed retain their IDs, parameters and spec bytes. Fresh cycles through dev, final and unseen variants and uses a reserved quarter of each variant’s parameter hashes. For each seen family, dev, final and fresh sample a bounding-box extent at least 2 mm above the training maximum. The overlap audit checks base signatures and reports each eval spec's nearest training spec using number-preserving character 5-gram Jaccard. It also reports the normalized distance to the nearest training base signature. A family mismatch has distance 1.

## Run on Halo

On the official Ubuntu Halo image, the non-root bootstrap installs hash-pinned CPython 3.12 amd64 wheels into a Python target directory and extracts the eight hash-pinned Ubuntu Noble libraries from fixed package URLs with `dpkg-deb`. The image provides libseccomp. It prints shell environment assignments to stdout. Run the following in the same shell before invoking the generator or grader.

```sh
cad_env=$(bash competition/cad/bootstrap.sh) && eval "$cad_env"
export PYTHONPATH="$CAD_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CAD_LD_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m competition.cad.grade --items items.jsonl --completions completions.jsonl --out results.json
```

The completions file contains one `{"id", "reply"}` record per reply. If a reply includes several fences, the last Python or unlabelled fence supplies the program. The grader preserves input order, including repeated IDs, and reports overall and per-family counts, pass rates, and mean scores.

To build a bundle for the current Halo image and Python ABI, run `bash competition/cad/build_bundle.sh /tmp/cad-runtime.tar.gz`. It also writes `cad-runtime.tar.gz.sha256`. Pass the archive location and digest through `CAD_BUNDLE_URL` and `CAD_BUNDLE_SHA256`, or use `bootstrap.sh --bundle-url URL --sha256 SHA256`. The installer verifies the archive before extracting it and caches the result by Python ABI, architecture, and digest.

## Compare solids

Each candidate runs in its own isolated Python process with a fresh working directory and resource limits. On Linux it uses a seccomp allowlist after loading CAD, drops root to `nobody` when applicable, and enters a network namespace if the host permits it. macOS uses `sandbox-exec` and monitors process RSS. In Linux batches a supervisor preloads CAD once and forks one child per reply. The supervisor receives candidate source only. A separate comparison supervisor forks a disposable, CPU- and memory-limited child for each exported BREP and its one reference. The grader enforces a wall timeout, validates the returned metrics, and awards zero on comparison failure. The items file must come from a trusted generator because the comparison child executes its reference source.

The comparison translates the candidate to the reference bounding-box centre. A pass requires solid IoU of at least **0.9999**, bounding-box extents within **0.01 mm**, and a maximum sampled two-sided boundary deviation of **0.02 mm**. The grader samples a trimmed 10 × 10 UV grid on each face and nine points on each edge. It finds an interior point when trimming excludes every grid point. IoU uses adaptive integration of solid and intersection volumes. The grader measures exact point-to-boundary distances with Open Cascade, including internal surfaces. Byte-identical BREP exports against a validated reference prove equivalence directly.

A pass scores **0.85 × IoU + 0.15**. A wrong shape scores **0.6 × IoU × boundary agreement**. Agreement is the product of the two directional fractions of points within 0.02 mm. The product penalizes both omitted and added geometry. Other outcomes score zero. Pass@1 counts passes only.

Run the calibration and sandbox tests with `python -m pytest -q -s competition/tests/test_cad_*.py`.
