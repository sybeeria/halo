---
title: Halo CAD
emoji: 📐
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
short_description: Fine-tuning Ministral 3 8B to write editable CAD in Python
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

# Teaching Ministral 3 8B to write CAD

Team lead: @sybeeria

For the White Circle Halo Competition (ft-mistral), we used Halo to fine-tune
Ministral 3 8B on part descriptions and build123d programs. Our adapter, B1,
matched the target geometry in 655 of 1,800 attempts on 600 synthetic designs.
The base model matched once. We saw results on these designs during checkpoint selection.

Slide the upright height from 40 to 80 mm. Each millimetre has a saved build,
so the viewer works without calling the model.
Download the Python to change the dimensions or the STEP file to open the solid in CAD.

The [82-second recording](gallery/halo-cad-demo.mp4) shows B1 correcting the
drilling direction on a block, then a separate bracket edit and STEP export.
It replays selected responses with waiting time removed. The [study](gallery/trials.csv)
includes failures. The [report](writeup.md) covers the experiments and reproduction commands.

When using B1 directly, keep the [full system instruction](gallery/b1-messages.json)
and replace the second message with your part description.
Treat generated Python as untrusted and verify the dimensions before use.
