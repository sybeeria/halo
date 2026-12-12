---
title: Halo CAD
emoji: 📐
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
short_description: Generate CAD, inspect a part, edit its dimensions and export STEP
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
The bracket uses two verified STEP exports from the same program. You can
rotate it and download either height without starting a GPU. The
[report](writeup.md) covers the experiments, failures and reproduction commands.
The workbench uses Modal for model inference and isolated CAD builds.
A correction uses a second model call. Numeric edits run on CPU without inference.
The [walkthrough](gallery/halo-cad-demo.mp4) replays a selected repair
and a separate bracket edit. The [study](gallery/trials.csv) includes failures.
When using B1 directly, keep the [full system instruction](gallery/b1-messages.json)
and replace the second message with your part description.
Treat generated Python as untrusted and verify the dimensions before use.
