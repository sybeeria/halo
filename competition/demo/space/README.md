---
title: Halo CAD
emoji: 📐
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
short_description: Edit a saved bracket, download STEP and watch a CAD repair
fullWidth: true
pinned: false
models:
- sybeeria/halo-cad-ministral3-8b-lora
datasets:
- sybeeria/halo-cad-sft
- sybeeria/halo-cad-eval
- FreedomIntelligence/CADBench
- AICAD/Text2CAD-Bench
---

# From a sentence to an editable CAD part

Team lead: @sybeeria

Built with Halo for the White Circle Halo Competition, track ft-mistral.
Rotate the saved B1 bracket and switch the upright height from 48 to 62 mm.
Each height has a matching Python program and a verified STEP file to download.
The example runs in your browser without calling the model.

The [82-second recording](gallery/halo-cad-demo.mp4) shows B1 correcting the
drilling direction on a block, then a separate bracket edit and STEP export.
It replays selected responses with waiting time removed. The [study](gallery/trials.csv)
includes failures. The [report](writeup.md) covers the experiments and reproduction commands.

When using B1 directly, keep the [full system instruction](gallery/b1-messages.json)
and replace the second message with your part description.
Treat generated Python as untrusted and verify the dimensions before use.
