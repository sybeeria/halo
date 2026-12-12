"""Warm, single-caller Linux supervisor for inspecting and exporting untrusted programs."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from competition.cad.grade import _environment, _nobody, _read_reply, _runtime_paths, _unshare


@contextlib.contextmanager
def builder():
    """Two fresh sandbox children per part, one for code and one for its BREP."""
    if sys.platform != "linux":
        raise OSError("CAD inspection requires the Linux worker")
    script = Path(__file__).resolve().with_name("export_brep.py")
    paths = _runtime_paths()
    uid, gid = _nobody()
    command = [
        *_unshare(),
        os.path.realpath(sys.executable),
        "-I",
        "-B",
        "-S",
        str(script),
        str(uid),
        str(gid),
        str(script.parents[2]),
        *paths,
    ]
    with tempfile.TemporaryDirectory(prefix="halo-inspect-") as work:
        if uid != -1:
            os.chown(work, uid, gid)
        with subprocess.Popen(
            command,
            cwd=work,
            env=_environment(paths),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as child:
            try:
                if _read_reply(child, 60) != b"ready\n":
                    raise RuntimeError("Inspection worker unavailable")

                def build(code, *, artifacts=False, readback=False):
                    child.stdin.write(json.dumps([code, artifacts, readback]).encode() + b"\n")
                    child.stdin.flush()
                    return json.loads(_read_reply(child, 80))

                yield build
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()


@contextlib.contextmanager
def runtime():
    for line in Path("/opt/halo-cad.env").read_text().splitlines():
        key, sep, value = line.removeprefix("export ").partition("=")
        if not sep or key not in {"CAD_PYTHONPATH", "CAD_LD_LIBRARY_PATH"}:
            raise ValueError("Invalid CAD runtime")
        os.environ[key] = value
    with builder() as build:
        yield build
