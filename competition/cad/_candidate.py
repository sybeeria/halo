"""Standalone sandbox child. Run with python -I -S and only a candidate on stdin."""

import base64
import builtins
import contextlib
import ctypes
import errno
import functools
import importlib
import io
import json
import math
import os
import resource
import signal
import struct
import sys
import tempfile
import time

EXIT_IMPORT = 10
EXIT_EXCEPTION = 11
EXIT_MISSING = 12
EXIT_INVALID = 13
BREP_LIMIT = 8 << 20


def limits(cpu):
    pairs = [
        (resource.RLIMIT_CPU, cpu),
        (resource.RLIMIT_NPROC, 0),
        (resource.RLIMIT_FSIZE, BREP_LIMIT),
        (resource.RLIMIT_CORE, 0),
    ]
    if sys.platform == "linux":
        pairs.append((resource.RLIMIT_AS, 4 << 30))
    for kind, limit in pairs:
        _, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(kind, (limit, limit))


def linux_lockdown():
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x00050000 | errno.EPERM)
    if not context:
        raise RuntimeError("Could not create seccomp filter")
    try:
        # CAD is preloaded. It needs memory and the inherited stdio, without access
        # to new descriptors, the network, child processes or other processes.
        for name in (
            "brk",
            "mmap",
            "mmap2",
            "munmap",
            "mprotect",
            "mremap",
            "madvise",
            "read",
            "write",
            "readv",
            "writev",
            "close",
            "fstat",
            "fstat64",
            "lseek",
            "futex",
            "futex_time64",
            "clock_gettime",
            "clock_gettime64",
            "gettimeofday",
            "clock_nanosleep",
            "nanosleep",
            "sched_yield",
            "getrandom",
            "getpid",
            "gettid",
            "getuid",
            "geteuid",
            "getgid",
            "getegid",
            "rt_sigaction",
            "rt_sigprocmask",
            "rt_sigreturn",
            "sigaltstack",
            "exit",
            "exit_group",
        ):
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(context, 0x7FFF0000, number, 0):
                raise RuntimeError(f"Could not allow {name} in seccomp filter")
        if lib.seccomp_load(context):
            raise RuntimeError("Could not activate seccomp filter")
    finally:
        lib.seccomp_release(context)


def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    allowed = {"build123d", "__future__", "math", "typing", "copy", "itertools", "functools", "dataclasses", "enum"}
    if level or name.partition(".")[0] not in allowed:
        raise ImportError(f"Import denied: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def audit(event, args):
    if event in {
        "open",
        "os.system",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.posix_spawn",
        "os.kill",
        "os.killpg",
        "ctypes.dlopen",
    } or event.startswith(("socket.", "subprocess.")):
        raise PermissionError(f"Sandbox denies {event}")


def preload():
    # Load the supported modules before filesystem access is disabled.
    for name in ("__future__", "math", "typing", "copy", "itertools", "functools", "dataclasses", "enum"):
        importlib.import_module(name)

    from build123d import BuildPart, Shape  # noqa: PLC0415
    from OCP.BRepTools import BRepTools  # noqa: PLC0415
    from OCP.OSD import OSD_Parallel, OSD_ThreadPool  # noqa: PLC0415
    from OCP.TopoDS import TopoDS, TopoDS_Iterator  # noqa: PLC0415

    # build123d requests parallel booleans. The sandbox forbids thread creation,
    # so route OCCT through a single-thread pool before enabling the filter.
    OSD_Parallel.SetUseOcctThreads_s(True)
    pool = OSD_ThreadPool.DefaultPool_s(1)
    if pool.NbThreads() != 1:
        pool.Init(1)
    return Shape, io.BytesIO, BRepTools.Write_s, TopoDS.Solid, BuildPart, TopoDS_Iterator


def sole_solid(wrapped, iterator):
    stack = [wrapped]
    solid = None
    while stack:
        node = stack.pop()
        kind = node.ShapeType().name
        if kind == "TopAbs_SOLID" and solid is None:
            solid = node
        elif kind == "TopAbs_COMPOUND":
            children = iterator(node)
            if not children.More():
                return None
            while children.More():
                stack.append(children.Value())
                children.Next()
        else:
            return None
    return solid


def run_candidate(source, output, runtime):
    Shape, buffer_type, write_brep, cast_solid, BuildPart, iterator = runtime
    env = dict(vars(builtins), __import__=restricted_import)
    try:
        if sys.platform == "linux":
            linux_lockdown()
        sys.addaudithook(audit)
    except Exception:
        return EXIT_IMPORT
    try:
        namespace = {"__name__": "__cad_candidate__", "__builtins__": env}
        exec(compile(source, "<candidate>", "exec"), namespace)
    except ImportError:
        return EXIT_IMPORT
    except BaseException:
        return EXIT_EXCEPTION
    if "result" not in namespace:
        return EXIT_MISSING
    try:
        shape = namespace["result"]
        if isinstance(shape, BuildPart):
            shape = shape.part
        if not isinstance(shape, Shape) or shape.wrapped is None:
            return EXIT_INVALID
        solid = sole_solid(shape.wrapped, iterator)
        if solid is None:
            return EXIT_INVALID
        data = buffer_type()
        write_brep(cast_solid(solid), data)
        if data.tell() > BREP_LIMIT:
            return EXIT_INVALID
        output.write(data.getbuffer())
        output.flush()
    except BaseException:
        return EXIT_INVALID
    return 0


@functools.cache
def _proc_pidinfo():
    return ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo


def darwin_memory_exceeded(pid):
    task = ctypes.create_string_buffer(128)
    if _proc_pidinfo()(pid, 4, ctypes.c_uint64(0), task, len(task)) >= 16:
        _, resident = struct.unpack_from("=QQ", task)
        return resident > 1 << 30
    return False


def wait_for(pid, timeout, *, monitor_memory=False):
    deadline = time.monotonic() + timeout
    while True:
        finished, status = os.waitpid(pid, os.WNOHANG)
        if finished:
            return os.waitstatus_to_exitcode(status)
        if monitor_memory and darwin_memory_exceeded(pid):
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return -signal.SIGKILL
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return -signal.SIGXCPU
        time.sleep(min(0.005, remaining))


def run_batch_job(source, timeout, runtime):
    with tempfile.TemporaryDirectory(prefix="halo-cad-job-") as work, tempfile.TemporaryFile() as output:
        pid = os.fork()
        if pid == 0:
            try:
                os.chdir(work)
                with open("/dev/null", "r+b") as discard:
                    for fd in (0, 1, 2):
                        os.dup2(discard.fileno(), fd)
                # Erase inherited descriptors, including the supervisor protocol.
                for fd in map(int, os.listdir("/proc/self/fd")):
                    if fd > 2 and fd != output.fileno():
                        with contextlib.suppress(OSError):
                            os.close(fd)
                limits(math.ceil(timeout) + 1)
                status = run_candidate(source, output, runtime)
            except BaseException:
                status = EXIT_EXCEPTION
            os._exit(status)
        status = wait_for(pid, timeout)
        output.seek(0)
        return status, output.read(BREP_LIMIT + 1) if status == 0 else b""


def main():
    mode, uid, gid, cpu, *paths = sys.argv[1:]
    if int(uid) != -1:
        os.setgroups([])
        os.setgid(int(gid))
        os.setuid(int(uid))
    sys.path[:0] = paths
    if mode == "single":
        limits(int(cpu))
        source = sys.stdin.buffer.read()
        output = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
        try:
            runtime = preload()
        except Exception:
            return EXIT_IMPORT
        return run_candidate(source, output, runtime)

    # The supervisor holds the candidate source only. References stay in
    # the grader. Save its reply channel separately from native CAD stdout.
    writer = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    try:
        runtime = preload()
    except Exception:
        return EXIT_IMPORT
    print("ready", file=writer, flush=True)
    for line in sys.stdin:
        source, timeout = json.loads(line)
        status, data = run_batch_job(source, timeout, runtime)
        print(json.dumps([status, base64.b64encode(data).decode()]), file=writer, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
