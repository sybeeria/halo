"""Local-only workbench with private, ephemeral Modal compute. No public web functions."""

import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import modal

from competition.venue.cad_app import CODE, resources, serve_image
from competition.venue.cad_worker import Rebuilder
from competition.venue.study import cpu

app = modal.App("halo-cad-private-preview")
Editor = app.cls(**{**cpu, "scaledown_window": 60}, timeout=95, max_containers=1)(Rebuilder)
if modal.is_local():
    helper = "competition/demo/generation.py"
    serve_image = serve_image.add_local_file(Path(__file__).resolve().parents[2] / helper, str(CODE / helper))


@app.cls(image=serve_image, **{**resources, "scaledown_window": 60, "startup_timeout": 480})
class PreviewModel:
    @modal.enter()
    def start(self):
        sys.path.insert(0, str(CODE))
        from competition.eval.cad_eval import server  # noqa: PLC0415
        from competition.eval.study import ADAPTER, BASE  # noqa: PLC0415

        begin = time.monotonic()
        self.work = tempfile.TemporaryDirectory()
        options = SimpleNamespace(
            model=ADAPTER, base_model=BASE, base_url=None, server_model=None, out=Path(self.work.name), seed=1
        )
        self.server = server(options)
        self.url, _, self.identity = self.server.__enter__()
        self.startup_seconds = time.monotonic() - begin
        self.requests = 0

    @modal.method()
    def complete(self, spec, seed, messages):
        from competition.demo.generation import generate  # noqa: PLC0415

        self.requests += 1
        return generate(self.url, self.identity["id"], spec, seed, messages, self.requests == 1, self.startup_seconds)

    @modal.exit()
    def close(self):
        self.server.__exit__(None, None, None)
        self.work.cleanup()


def local_app(live, site, seed):
    from fastapi import FastAPI  # noqa: PLC0415
    from fastapi.responses import RedirectResponse  # noqa: PLC0415
    from fastapi.staticfiles import StaticFiles  # noqa: PLC0415
    from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: PLC0415

    from competition.demo.protocol import DAILY_LIMIT  # noqa: PLC0415
    from competition.demo.workbench import RequestError, Workbench, mount_editor  # noqa: PLC0415

    editor = Editor()
    model = PreviewModel() if live else None
    calls = 0

    async def build(code):
        return await editor.rebuild.remote.aio(code)

    async def generate(spec, messages):
        nonlocal calls
        if calls >= DAILY_LIMIT:
            raise RequestError(429, "This private preview has reached its generation limit.")
        calls += 1
        request_seed = (seed + calls - 1) % 2**32 if seed >= 0 else None
        result = await model.complete.remote.aio(spec, request_seed, messages)
        if not result["code"]:
            return {**result, "error": "no_code"}
        return {**result, **await build(result["code"])}

    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    web.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    mount_editor(web, Workbench(build, generate if live else None))
    if site:
        web.mount("/", StaticFiles(directory=site, html=True))
    else:
        web.add_api_route("/", lambda: RedirectResponse("/editor/"))
    return web


@app.local_entrypoint()
def main(port: int = 8741, live: bool = False, site: str = "", seed: int = -1):
    import uvicorn  # noqa: PLC0415

    if not -1 <= seed < 2**32:
        raise ValueError("Use -1 for random sampling or a 32-bit starting seed")
    uvicorn.run(local_app(live, site, seed), host="127.0.0.1", port=port, access_log=False, proxy_headers=False)
