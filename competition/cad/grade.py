"""Execute model code in isolation and compare its BREP against a trusted reference."""

import argparse
import base64
import contextlib
import functools
import importlib.util
import json
import math
import os
import pwd
import select
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

from ._candidate import BREP_LIMIT, EXIT_EXCEPTION, EXIT_IMPORT, EXIT_INVALID, EXIT_MISSING, darwin_memory_exceeded
from ._compare import BBOX_TOL_MM, BOUNDARY_TOL_MM, IOU_MIN
from .generate import read_jsonl
from .prompt import extract_code

COMPARE_TIMEOUT = 15
WRONG_SHAPE_WEIGHT = 0.6
EXIT_ERRORS = {
    EXIT_IMPORT: "import_error",
    EXIT_EXCEPTION: "exception",
    EXIT_MISSING: "no_result",
    EXIT_INVALID: "invalid_solid",
    -signal.SIGXCPU: "timeout",
}
SOURCE_LIMIT = 128 << 10


@functools.cache
def _nobody():
    if sys.platform == "linux" and os.geteuid() == 0:
        account = pwd.getpwnam("nobody")
        return account.pw_uid, account.pw_gid
    return -1, -1


@functools.cache
def _unshare():
    path = shutil.which("unshare") if sys.platform == "linux" else None
    if path:
        probe = subprocess.run([path, "-n", "--", "/bin/true"], env={}, capture_output=True, timeout=2)
        if probe.returncode == 0:
            return [path, "-n", "--"]
    return []


@functools.cache
def _candidate_source():
    return Path(__file__).with_name("_candidate.py").read_text(encoding="utf-8")


def _runtime_paths():
    configured = os.environ.get("CAD_PYTHONPATH", "")
    if configured:
        paths = configured.split(os.pathsep)
    else:
        cad = importlib.util.find_spec("build123d")
        paths = [str(Path(cad.origin).parent.parent)] if cad and cad.origin else []
        paths.extend(site.getsitepackages())
    return list(dict.fromkeys(str(Path(path).resolve()) for path in paths if path and Path(path).is_dir()))


def _command(workspace, timeout, paths, mode="single"):
    uid, gid = _nobody()
    python = os.path.realpath(sys.executable)
    command = [
        python,
        "-I",
        "-B",
        "-S",
        "-c",
        _candidate_source(),
        mode,
        str(uid),
        str(gid),
        str(math.ceil(timeout) + 1),
        *paths,
    ]
    if sys.platform == "linux":
        return [*_unshare(), *command]
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
        runtime = {os.path.realpath(sys.base_prefix), "/System", "/usr/lib", "/usr/share", *paths}
        readable = " ".join(f"(subpath {json.dumps(path)})" for path in sorted(runtime))
        work = f"(subpath {json.dumps(workspace)})"
        profile = (
            "(version 1) (allow default) (deny network*) (deny process-fork) "
            "(deny file-read-data) (deny file-write*) "
            f'(allow file-read-data (literal "/") (literal {json.dumps(python)}) {readable} {work}) '
        )
        return ["/usr/bin/sandbox-exec", "-p", profile, *command]
    raise OSError("CAD sandbox requires Linux seccomp or macOS sandbox-exec")


def _communicate(child, payload, timeout):
    if sys.platform != "darwin":
        child.communicate(payload, timeout=timeout)
        return
    # Apple Silicon reserves a large virtual address range in dyld.
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        try:
            child.communicate(payload, timeout=min(0.05, max(0, remaining)))
            return
        except subprocess.TimeoutExpired:
            if remaining <= 0:
                raise
            payload = None
            if darwin_memory_exceeded(child.pid):
                raise MemoryError from None


def _environment(paths):
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    libraries = os.environ.get("CAD_LD_LIBRARY_PATH")
    if not libraries:
        libraries = os.pathsep.join(
            str(Path(path).parent / "lib") for path in paths if (Path(path).parent / "lib" / "libGL.so.1").is_file()
        )
    if libraries:
        env["LD_LIBRARY_PATH"] = libraries
    return env


def _execute(code, timeout):
    try:
        payload = code.encode()
    except UnicodeError:
        return "exception", None
    if len(payload) > SOURCE_LIMIT:
        return "exception", None
    paths = _runtime_paths()
    with tempfile.TemporaryDirectory(prefix="halo-cad-") as directory, tempfile.TemporaryFile() as output:
        workspace = os.path.realpath(directory)
        uid, gid = _nobody()
        if uid != -1:
            os.chown(workspace, uid, gid)
        try:
            with subprocess.Popen(
                _command(workspace, timeout, paths),
                cwd=workspace,
                env=_environment(paths),
                stdin=subprocess.PIPE,
                stdout=output,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            ) as child:
                try:
                    _communicate(child, payload, timeout)
                except (subprocess.TimeoutExpired, MemoryError) as error:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    return ("timeout" if isinstance(error, subprocess.TimeoutExpired) else "exception"), None
                if child.returncode:
                    return EXIT_ERRORS.get(child.returncode, "exception"), None
        except (OSError, subprocess.TimeoutExpired):
            return "import_error", None
        output.seek(0)
        data = output.read(BREP_LIMIT + 1)
        return _checked_brep(data)


def _checked_brep(data):
    if not data or len(data) > BREP_LIMIT:
        return "invalid_solid", None
    return "ok", data


def _outcome(error_class, iou=None, agreement=None, boundary_max=None):
    passed = error_class == "ok"
    if passed:
        score = 0.85 * iou + 0.15
    elif error_class == "wrong_shape":
        score = WRONG_SHAPE_WEIGHT * iou * agreement
    else:
        score = 0.0
    return {
        "passed": passed,
        "score": score,
        "iou": iou,
        "error_class": error_class,
        "boundary_agreement": agreement,
        "boundary_max_mm": boundary_max,
    }


def _comparison_outcome(status, record):
    if status:
        return _outcome("timeout" if status == -signal.SIGXCPU else "invalid_solid")
    try:
        iou, bbox_delta, boundary_max, agreement = json.loads(record)
        if not all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0
            for value in (iou, bbox_delta, boundary_max, agreement)
        ):
            raise ValueError("Invalid CAD metrics")
        if iou > 1 or agreement > 1 or (boundary_max <= BOUNDARY_TOL_MM) != (agreement == 1):
            raise ValueError("Inconsistent CAD metrics")
    except (TypeError, ValueError, OverflowError, RecursionError):
        return _outcome("invalid_solid")
    passed = iou >= IOU_MIN and bbox_delta <= BBOX_TOL_MM and boundary_max <= BOUNDARY_TOL_MM
    return _outcome("ok" if passed else "wrong_shape", iou, agreement, boundary_max)


@contextlib.contextmanager
def _comparisons():
    paths = _runtime_paths()
    root = str(Path(__file__).resolve().parents[2])
    env = {**_environment(paths), "PYTHONPATH": os.pathsep.join([root, *paths])}
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "competition.cad._compare"],
        cwd=root,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as child:
        try:
            if _read_reply(child, 60) != b"ready\n":
                raise OSError("Unexpected CAD comparison supervisor handshake")

            def compare(data, source, timeout):
                if child.poll() is not None:
                    return _compare_one(data, source, timeout)
                timeout = min(timeout, COMPARE_TIMEOUT)
                payload = [base64.b64encode(data).decode(), source, timeout]
                try:
                    child.stdin.write(json.dumps(payload).encode() + b"\n")
                    child.stdin.flush()
                    status, record = json.loads(_read_reply(child, timeout + 2))
                    if type(status) is not int or not isinstance(record, str) or len(record) > 4096:
                        return _outcome("invalid_solid")
                except (subprocess.TimeoutExpired, OSError, EOFError, ValueError, TypeError) as error:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    return _outcome("timeout" if isinstance(error, subprocess.TimeoutExpired) else "invalid_solid")
                return _comparison_outcome(status, record)

            yield compare
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def _grade(reply, item, timeout, execute, compare):
    code = extract_code(reply)
    if code is None:
        return _outcome("no_code")
    error, data = execute(code, timeout)
    if error != "ok":
        return _outcome(error)
    return compare(data, item["reference_code"], timeout)


def _compare_one(data, source, timeout):
    try:
        with _comparisons() as compare:
            return compare(data, source, timeout)
    except subprocess.TimeoutExpired:
        return _outcome("timeout")
    except (OSError, EOFError):
        return _outcome("invalid_solid")


def grade(reply: str, item: dict, *, timeout: float = 60):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    return _grade(reply, item, timeout, _execute, _compare_one)


def _read_reply(child, timeout):
    if not select.select([child.stdout], [], [], timeout)[0]:
        raise subprocess.TimeoutExpired(child.args, timeout)
    line = child.stdout.readline()
    if not line:
        raise EOFError("CAD candidate supervisor exited")
    return line


def _batch(jobs):
    paths = _runtime_paths()
    results = []
    with tempfile.TemporaryDirectory(prefix="halo-cad-worker-") as work:
        uid, gid = _nobody()
        if uid != -1:
            os.chown(work, uid, gid)
        with subprocess.Popen(
            _command(work, 60, paths, mode="batch"),
            cwd=work,
            env=_environment(paths),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as child:
            try:
                if _read_reply(child, 60) != b"ready\n":
                    raise RuntimeError("Unexpected CAD supervisor handshake")

                def execute(code, timeout):
                    if len(code.encode(errors="surrogatepass")) > SOURCE_LIMIT:
                        return "exception", None
                    child.stdin.write(json.dumps([code, timeout]).encode() + b"\n")
                    child.stdin.flush()
                    status, payload = json.loads(_read_reply(child, timeout + 2))
                    if status:
                        return EXIT_ERRORS.get(status, "exception"), None
                    return _checked_brep(base64.b64decode(payload, validate=True))

                with _comparisons() as compare:
                    for reply, item in jobs:
                        results.append(_grade(reply, item, 60, execute, compare))
            except (OSError, EOFError, subprocess.TimeoutExpired):
                # Retry using independent children if the supervisor itself failed.
                pass
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    results.extend(grade(reply, item) for reply, item in jobs[len(results) :])
    return results


def _single_candidate_batch(jobs):
    results = []
    try:
        with _comparisons() as compare:
            for reply, item in jobs:
                results.append(_grade(reply, item, 60, _execute, compare))
    except (OSError, EOFError, subprocess.TimeoutExpired):
        pass
    results.extend(grade(reply, item) for reply, item in jobs[len(results) :])
    return results


def grade_many(pairs, workers=4):
    """Grade (reply, item) pairs in order, warming separate candidate workers on Linux."""
    if workers < 1:
        raise ValueError("workers must be positive")
    pairs = list(pairs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if len(pairs) <= workers:
            return list(pool.map(lambda pair: grade(*pair), pairs))
        groups = [pairs[index::workers] for index in range(workers)]
        indexed = pool.map(_batch if sys.platform == "linux" else _single_candidate_batch, groups)
        return [row for batch in zip_longest(*indexed) for row in batch if row is not None]


def summarize(rows):
    def metrics(group):
        n = len(group)
        return {
            "count": n,
            "pass_rate": sum(row["passed"] for row in group) / n if n else 0.0,
            "mean_score": sum(row["score"] for row in group) / n if n else 0.0,
            "error_class_counts": dict(sorted(Counter(row["error_class"] for row in group).items())),
        }

    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    return {
        "overall": metrics(rows),
        "by_family": {family: metrics(group) for family, group in sorted(groups.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--completions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = {}
    for item in read_jsonl(args.items):
        if item["id"] in items:
            parser.error(f"duplicate item id {item['id']}")
        items[item["id"]] = item
    completions = list(read_jsonl(args.completions))
    if missing := {row["id"] for row in completions} - items.keys():
        parser.error(f"unknown item ids: {', '.join(sorted(missing))}")
    stats = grade_many(((row["reply"], items[row["id"]]) for row in completions), workers=args.workers)
    rows = [
        {"id": row["id"], "family": items[row["id"]]["family"], **result}
        for row, result in zip(completions, stats, strict=True)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": rows, "summary": summarize(rows)}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
