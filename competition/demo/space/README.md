---
title: Halo CAD
emoji: 📐
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
short_description: Edit a generated CAD bracket and verify its STEP geometry
fullWidth: true
pinned: false
models:
- sybeeria/halo-cad-ministral3-8b-lora
datasets:
- sybeeria/halo-cad-sft
- sybeeria/halo-cad-eval
---

# From a sentence to an editable CAD part

Team lead: @sybeeria

Built with Halo for the White Circle Halo Competition, track ft-mistral.
The bracket uses two verified STEP exports from the same program. You can
rotate it and download either height without starting a GPU. The
[report](writeup.md) covers the experiments, failures and reproduction commands.
The [live demo](https://sybeeria--halo-cad-demo-ui.us-east.modal.run/) runs on Modal.
Treat generated Python as untrusted and verify the dimensions before use.
