"""The same CPU-only runtime for private evaluation and interactive rebuilds."""

from pathlib import Path

import modal

CODE = Path("/code")
ROOT = Path(__file__).resolve().parents[2]
RUNTIME = "/opt/halo-cad"


def inspection_image(image):
    if not modal.is_local():
        return image
    cad = Path("competition/cad")
    for name in ("bootstrap.sh", "debs-noble-amd64.txt", "requirements-linux-x86_64-py312.txt"):
        image = image.add_local_file(ROOT / cad / name, str(CODE / cad / name), copy=True)
    image = image.run_commands(f"bash {CODE}/{cad}/bootstrap.sh --target {RUNTIME} > {RUNTIME}.env")
    image = image.add_local_dir(ROOT / cad, CODE / cad, ignore=["__pycache__", "*.txt", "*.sh"])
    for name in ("build.py", "export_brep.py"):
        path = Path("competition/demo") / name
        image = image.add_local_file(ROOT / path, str(CODE / path))
    return image


class Rebuilder:
    """Serial requests share a trusted interpreter. Each candidate runs in a new process."""

    @modal.enter()
    def warm(self):
        from competition.demo.build import runtime  # noqa: PLC0415

        self.session = runtime()
        self.build = self.session.__enter__()

    @modal.method()
    def rebuild(self, code):
        return self.build(code, artifacts=True)

    @modal.exit()
    def stop(self):
        self.session.__exit__(None, None, None)
