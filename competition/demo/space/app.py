"""Gradio interface, scripted client and isometric preview for the Halo CAD demo."""

import asyncio
import base64
import os
from pathlib import Path

import gradio as gr
import numpy as np
import requests
from gradio.processing_utils import save_bytes_to_cache
from gradio.utils import get_upload_folder
from PIL import Image

from competition.demo.protocol import DAILY_LIMIT, MAX_SPEC_CHARS
from competition.demo.revision import EXPLANATIONS

from .examples import EXAMPLES

EXAMPLE_SEED = 42
RECORDING = "https://huggingface.co/spaces/sybeeria/halo-cad/resolve/main/gallery/halo-cad-demo.mp4"
COLD_SECONDS = os.getenv("HALO_CAD_COLD_SECONDS", "165")
BUILD_ERRORS = {
    **EXPLANATIONS,
    "no_code": "The model did not return a complete Python code block.",
    "import_error": "The code could not import a supported CAD module.",
    "exception": "The generated code raised an error while building the part.",
    "no_result": "The generated code did not assign a shape to result.",
    "invalid_solid": "The code did not produce a single valid solid.",
    "timeout": "The part could not be built within the time limit.",
    "export_failed": "The solid could not be exported within the demo’s limits.",
}


def request_part(spec, seed=None):
    endpoint = os.environ["HALO_CAD_ENDPOINT"]
    key = os.environ["HALO_CAD_DEMO_KEY"]
    response = requests.post(
        endpoint, json={"spec": spec, "seed": seed}, headers={"Authorization": f"Bearer {key}"}, timeout=(10, 310)
    )
    if response.status_code in (413, 422, 429):
        return {"error": response.json()["error"]}
    response.raise_for_status()
    return response.json()


def render_isometric(mesh):
    vertices = np.asarray(mesh["vertices"], dtype=float)
    faces = np.asarray(mesh["faces"], dtype=int)
    # The three world axes have equal foreshortening. Positive camera Z faces the viewer.
    camera = np.array([[1, 1, 0], [-1, 1, 2], [1, -1, 1]], dtype=float)
    camera /= np.linalg.norm(camera, axis=1)[:, None]
    points = (vertices - (vertices.max(axis=0) + vertices.min(axis=0)) * 0.5) @ camera.T
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    light = np.array([-0.30, 0.40, 0.866])
    intensity = 0.45 + 0.55 * np.clip(normals @ light, 0, 1)
    shades = np.clip(np.array([0.34, 0.65, 0.84]) * intensity[:, None] + 0.08, 0, 1)
    # Interpolate depth per pixel. Sorting whole triangles can expose recessed faces
    # through a large triangle that spans both sides of an occlusion.
    width, height = 1440, 1080
    projected = points[:, :2]
    low, high = projected.min(axis=0), projected.max(axis=0)
    scale = 0.82 * min(np.array([width, height]) / (high - low))
    projected[:] = (projected - (low + high) / 2) * (scale * np.array([1, -1])) + [width / 2, height / 2]
    canvas = np.full((height, width, 3), [243, 246, 250], dtype=np.uint8)
    depth = np.full((height, width), -np.inf)
    colors = (shades * 255).astype(np.uint8)
    for (a, b, c), color in zip(points[faces], colors, strict=True):
        ab, ac = b - a, c - a
        determinant = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(determinant) < 1e-9:
            continue
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)[:2]).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)[:2]).astype(int)
        dx = np.arange(x0, x1)[None, :] + 0.5 - a[0]
        dy = np.arange(y0, y1)[:, None] + 0.5 - a[1]
        u = (dx * ac[1] - dy * ac[0]) / determinant
        v = (ab[0] * dy - ab[1] * dx) / determinant
        z = a[2] + u * ab[2] + v * ac[2]
        tile = depth[y0:y1, x0:x1]
        visible = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (z > tile)
        tile[visible] = z[visible]
        canvas[y0:y1, x0:x1][visible] = color
    return Image.fromarray(canvas).resize((720, 540), Image.Resampling.LANCZOS)


def format_result(result):
    code = result.get("code") or ""
    if error := result.get("error"):
        return code, None, None, None, BUILD_ERRORS.get(error, error)
    preview = render_isometric(result["mesh"])
    step = base64.b64decode(result["step"], validate=True)
    target = save_bytes_to_cache(step, "part.step", Path(get_upload_folder()))
    metrics = result["metrics"]
    dimensions = " × ".join(f"{value:,.3f}" for value in metrics["bbox"])
    measurements = (
        f"Bounding box (X × Y × Z)  {dimensions} mm\n"
        f"Volume  {metrics['volume']:,.3f} mm³\n"
        f"Solid count  {metrics['solid_count']}"
    )
    status = "Solid built. We haven’t checked whether it matches your specification."
    if unused := result.get("unused_dimensions"):
        status += f"\nWarning — the code never reads {', '.join(unused)}. Check for missing features."
    return code, preview, target, measurements, status


def create_demo(run_part):
    async def generate(spec):
        seed = EXAMPLE_SEED if isinstance(spec, str) and spec.strip() in EXAMPLES.values() else None
        result = await run_part(spec, seed)
        return await asyncio.to_thread(format_result, result)

    with gr.Blocks(title="Halo CAD", delete_cache=(600, 3600), analytics_enabled=False) as demo:
        gr.Markdown("# Halo CAD\nDescribe a mechanical part to generate build123d code and a STEP file.")
        gr.Markdown(
            f"Unedited examples use seed {EXAMPLE_SEED}. A cold request can take about {COLD_SECONDS} s. "
            f"The demo shares {DAILY_LIMIT} requests per UTC day, including failed builds. "
            "A solid can build even if its dimensions are wrong."
        )
        example = gr.Dropdown(list(EXAMPLES), label="Example", value=None)
        spec_input = gr.Textbox(label="Part specification", lines=5, max_lines=12, max_length=MAX_SPEC_CHARS)
        submit = gr.Button("Generate", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)
        gr.Markdown(f"[Watch the recorded example]({RECORDING}) without using a request.")
        with gr.Row():
            image_output = gr.Image(label="Isometric preview", format="png", interactive=False)
            with gr.Column():
                measurements_output = gr.Textbox(label="Measurements", lines=3, interactive=False)
                downloads = gr.File(label="Download STEP", interactive=False)
        code_output = gr.Code(label="build123d code", language="python", interactive=False)
        example.change(EXAMPLES.get, inputs=example, outputs=spec_input, queue=False, api_visibility="private")
        submit.click(
            generate,
            inputs=spec_input,
            outputs=[code_output, image_output, downloads, measurements_output, status],
            api_name="generate",
            api_visibility="undocumented",
            concurrency_limit=1,
        )
    return demo.queue(max_size=8, api_open=False)
