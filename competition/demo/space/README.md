---
title: Halo CAD
emoji: 📐
colorFrom: blue
colorTo: slate
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
suggested_hardware: cpu-basic
pinned: false
---

# Halo CAD

This Space was made for the White Circle Halo Competition. It turns a plain-text
mechanical part specification into build123d code, an isometric preview,
measurements, and a downloadable STEP file.

The Space calls a Modal endpoint. Set `HALO_CAD_ENDPOINT` to the endpoint URL
and `HALO_CAD_DEMO_KEY` to its shared secret. The cold-start note uses the
measured startup from the demo run. Set `HALO_CAD_COLD_SECONDS` to override it
after a new measurement. The examples use a fixed inference seed.
