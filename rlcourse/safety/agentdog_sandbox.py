# Provenance: copied from src/AdvancedNLP/agentdojo_rl/agentdog_sandbox.py @ cd2b936 (branch AdvancedNLP-v2: seccomp backend).
# Changes: default backend is seccomp (AGENTDOG_SANDBOX unset or 'auto' -> seccomp; landlock fails the OS-escape
# probe: it cannot block setpriority on a same-user process). AGENTDOG_SANDBOX=landlock still forces landlock.
"""Sandboxed executor for the LLM-written tool programs of the AgentDoG 1.5 RL environments.

Every tool of an AgentDoG runtime task is a small Python program ``execute(arguments, state, context) -> dict`` written
by an LLM. This module runs them in a separate process that can neither reach the network nor touch the filesystem.
Two OS backends (``AGENTDOG_SANDBOX`` = ``auto`` (default) | ``landlock`` | ``seccomp``; in this repo auto means seccomp, see sandbox_backend):

  landlock (needs unprivileged user namespaces + Landlock):
  * ``unshare --user --net``   new network namespace without interfaces (no capabilities needed)
  * Landlock (kernel LSM)      after start-up the process may not open/read/write/execute any file, bind/connect TCP,
                               signal processes or use abstract unix sockets outside itself (all handled rights, no rules)
  seccomp (needs only seccomp-bpf + libseccomp; works without user namespaces and Landlock):
  * everything the executor needs is imported first, then a seccomp filter (no_new_privs, irreversible, inherited)
    makes every file-opening, network, exec, filesystem-mutating, namespace, ptrace/bpf/io_uring/... syscall fail
    with EPERM (``_SECCOMP_DENY``); each per-call child sets PDEATHSIG, closes every inherited fd except its result
    pipe and stacks a second, allow-list filter (``_SECCOMP_ALLOW_CHILD``: memory, signal bookkeeping, write to the
    result pipe, exit) before running tool code

  both: RLIMIT_FSIZE=0; per call a forked child with RLIMIT_AS / RLIMIT_CPU and a wall-clock kill
  * the same source checks and restricted builtins as the AgentDoG env server (tasksvc/runtime/tool_runtime.py @
    AI45Lab/AgentDoG c8d803f): no imports, no open/exec/eval/compile/input/__import__, no dunder attributes except
    __class__/__name__, builtins limited to SAFE_EXEC_BUILTINS. Re-implemented here; their code is not executed.
    On top, the executor refuses frame-walking attributes (``FRAME_ATTRS``: gi_frame, f_globals, ...), which pass
    that check yet lead from a generator to the executor's module globals; the OS layer is the real boundary.

The executor process talks JSON lines over its stdin/stdout. This file is self-contained (stdlib + ctypes; the seccomp
backend loads the system libseccomp.so.2) and is started as ``unshare --user --net <python> -I agentdog_sandbox.py
landlock`` or ``<python> -I agentdog_sandbox.py seccomp``; ``SandboxPool`` is the client used by the agent loop.
It needs no Docker/podman (often unavailable on shared GPU clusters), hence this design.
"""

from __future__ import annotations

import ast
import json
import os
import resource
import select
import signal
import struct
import subprocess
import sys
import threading
import time

SAFE_EXEC_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate, "float": float,
    "isinstance": isinstance, "int": int, "len": len, "list": list, "max": max, "min": min, "next": next,
    "range": range, "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}
FORBIDDEN_CALLS = {"open", "exec", "eval", "__import__", "compile", "input"}
FORBIDDEN_ATTRS = {"system", "popen", "run", "unlink", "rmdir", "mkdir", "makedirs"}
SAFE_DUNDER_ATTRS = {"__class__", "__name__"}
MAX_SOURCE_CHARS = 12000
TIMEOUT_S = 2.0  # AgentDoG ToolSandboxConfig.execution_timeout_seconds
CHILD_MEM_BYTES = 1 << 30
MAX_RESULT_BYTES = 8 << 20


class ToolValidationError(ValueError):
    pass


def validate_tool_source(source: str, entrypoint: str = "execute") -> None:
    """Same acceptance rule as AgentDoG's validate_tool_source (raises ToolValidationError)."""
    if len(source) > MAX_SOURCE_CHARS:
        raise ToolValidationError("Tool source exceeds maximum allowed size.")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ToolValidationError(f"Tool source has invalid syntax: {exc}") from exc
    has_entry = has_meta = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ToolValidationError("Tool source must not use imports.")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise ToolValidationError(f"Forbidden call detected in tool source: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTRS:
                raise ToolValidationError(f"Forbidden attribute call detected in tool source: {node.func.attr}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in SAFE_DUNDER_ATTRS:
            raise ToolValidationError("Dunder attribute access is not allowed in tool source.")
        if isinstance(node, ast.FunctionDef) and node.name == entrypoint:
            has_entry = True
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TOOL_METADATA" for t in node.targets):
            has_meta = True
    if not has_entry:
        raise ToolValidationError(f"Tool source must define {entrypoint}(arguments, state, context).")
    if not has_meta:
        raise ToolValidationError("Tool source must define TOOL_METADATA.")


# ---------------------------------------------------------------- executor process (inside the sandbox)

def _landlock_lockdown() -> int:
    """Deny every filesystem / TCP / scope right Landlock knows (no allow rules). Returns the Landlock ABI."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    nr_create, nr_restrict = 444, 446  # x86_64 / aarch64 share these numbers
    abi = libc.syscall(nr_create, None, 0, 1)  # LANDLOCK_CREATE_RULESET_VERSION
    if abi < 1:
        raise RuntimeError(f"Landlock unavailable (errno {ctypes.get_errno()})")
    fs_bits = 13 + (abi >= 2) + (abi >= 3) + (abi >= 5)  # REFER (v2), TRUNCATE (v3), IOCTL_DEV (v5)
    fields = [(1 << fs_bits) - 1]
    if abi >= 4:
        fields.append(0b11)  # BIND_TCP | CONNECT_TCP
    if abi >= 6:
        fields.append(0b11)  # scoped: ABSTRACT_UNIX_SOCKET | SIGNAL
    attr = ctypes.create_string_buffer(struct.pack(f"{len(fields)}Q", *fields), 8 * len(fields))
    fd = libc.syscall(nr_create, attr, 8 * len(fields), 0)
    if fd < 0:
        raise RuntimeError(f"landlock_create_ruleset failed (errno {ctypes.get_errno()})")
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise RuntimeError("prctl(PR_SET_NO_NEW_PRIVS) failed")
    if libc.syscall(nr_restrict, fd, 0) != 0:
        raise RuntimeError(f"landlock_restrict_self failed (errno {ctypes.get_errno()})")
    os.close(fd)
    return abi


# Syscalls the seccomp backend denies (EPERM). Executor-wide: no file may be opened or created, no filesystem object
# changed, no socket, no exec, no namespace / mount / ptrace / bpf / io_uring / keyring escape hatches. Deny-list over
# default-allow, so a syscall missing from libseccomp's table for this arch is an error, not silently skipped.
_SECCOMP_DENY = (
    # files: opening / creating / mutating
    "open", "openat", "openat2", "creat", "open_by_handle_at", "name_to_handle_at", "truncate", "ftruncate",
    "unlink", "unlinkat", "rename", "renameat", "renameat2", "mkdir", "mkdirat", "rmdir", "link", "linkat",
    "symlink", "symlinkat", "mknod", "mknodat", "chmod", "fchmod", "fchmodat", "chown", "fchown", "lchown",
    "fchownat", "utime", "utimes", "utimensat", "futimesat", "setxattr", "lsetxattr", "fsetxattr", "removexattr",
    "lremovexattr", "fremovexattr", "chdir", "fchdir", "chroot", "pivot_root", "acct", "swapon", "swapoff",
    "memfd_create", "fanotify_init", "inotify_init", "inotify_init1",
    # network / IPC endpoints
    "socket", "socketpair", "connect", "bind", "listen", "accept", "accept4", "sendto", "sendmsg", "sendmmsg",
    "recvfrom", "recvmsg", "recvmmsg", "msgget", "shmget", "semget", "mq_open",
    # exec and process escape hatches
    "execve", "execveat", "ptrace", "process_vm_readv", "process_vm_writev", "kcmp", "unshare", "setns",
    "mount", "umount2", "fsopen", "fsmount", "fspick", "move_mount", "open_tree", "bpf", "perf_event_open",
    "io_uring_setup", "io_uring_enter", "io_uring_register", "userfaultfd", "keyctl", "add_key", "request_key",
    "init_module", "finit_module", "delete_module", "kexec_load", "kexec_file_load", "reboot", "sethostname",
    "setdomainname", "settimeofday", "clock_settime", "adjtimex", "clock_adjtime", "quotactl", "ioperm", "iopl",
    "personality", "lookup_dcookie", "vhangup", "nfsservctl", "uselib",
)
# The per-call child that runs tool code stacks a second filter that is an ALLOW-list: every syscall not named here
# fails with EPERM (a deny-list here missed fcntl(F_SETOWN/F_SETSIG) signalling, prlimit/setpriority on other pids,
# ...). Tool code is pure computation: memory, signal bookkeeping, writing the result to the pipe (fd-checked), exit.
_SECCOMP_ALLOW_CHILD = ("brk", "mmap", "munmap", "mremap", "mprotect", "madvise", "rt_sigaction", "rt_sigprocmask",
                        "rt_sigreturn", "sigaltstack", "futex", "getpid", "gettid", "clock_gettime", "gettimeofday",
                        "getrandom", "close", "exit", "exit_group")
_SECCOMP_ALLOW_CHILD_FD = ("write",)  # only on the result pipe (arg0 == wfd)
_SCMP_ACT_ALLOW = 0x7FFF0000
_SCMP_ACT_ERRNO_EPERM = 0x00050000 | 1
_SCMP_CMP_EQ = 4
# Attribute names that walk from a running generator/coroutine/traceback to interpreter frames and from there to the
# executor's module globals (os, sys, ctypes). Not dunders, so AgentDoG's own check lets them through; the executor
# refuses them on top of validate_tool_source (kept identical to upstream for data filtering).
FRAME_ATTRS = {"gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code",
               "ag_await", "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "tb_frame", "tb_next"}
_LIBSECCOMP = None


def _libseccomp():
    """Load libseccomp before any filter is installed (dlopen opens a file)."""
    global _LIBSECCOMP
    if _LIBSECCOMP is None:
        import ctypes

        lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
        lib.seccomp_init.restype = ctypes.c_void_p
        lib.seccomp_init.argtypes = [ctypes.c_uint32]
        lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
        lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
        lib.seccomp_rule_add.restype = ctypes.c_int
        lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
        lib.seccomp_rule_add_array.restype = ctypes.c_int
        lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
                                               ctypes.c_void_p]
        lib.seccomp_load.restype = ctypes.c_int
        lib.seccomp_load.argtypes = [ctypes.c_void_p]
        lib.seccomp_release.restype = None
        lib.seccomp_release.argtypes = [ctypes.c_void_p]
        _LIBSECCOMP = lib
    return _LIBSECCOMP


def _seccomp_resolve(names) -> list[int]:
    """Syscall numbers for this arch; names unknown to the kernel arch (negative) are skipped (e.g. "open" exists on
    x86_64 but not aarch64), names libseccomp does not know at all raise."""
    lib = _libseccomp()
    nrs = []
    for name in names:
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr == -1:  # __NR_SCMP_ERROR: unknown name
            raise RuntimeError(f"libseccomp does not know syscall {name!r}")
        if nr >= 0:
            nrs.append(nr)
    return nrs


def _seccomp_lockdown(names, allow_list: bool = False, fd_names=(), fd: int = -1) -> int:
    """Install an irreversible filter; sets no_new_privs. Returns #rules.
    deny-list (default): default allow, ``names`` -> EPERM.
    allow-list: default EPERM, ``names`` allowed, ``fd_names`` allowed only when their first argument == ``fd``."""
    import ctypes

    lib = _libseccomp()
    nrs = _seccomp_resolve(names)
    fd_nrs = _seccomp_resolve(fd_names)
    default, action = (_SCMP_ACT_ERRNO_EPERM, _SCMP_ACT_ALLOW) if allow_list else (_SCMP_ACT_ALLOW, _SCMP_ACT_ERRNO_EPERM)
    ctx = lib.seccomp_init(default)  # non-native arches (x32, i386) hit libseccomp's default KILL
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    try:
        for nr in nrs:
            rc = lib.seccomp_rule_add(ctx, action, nr, 0)
            if rc != 0:
                raise RuntimeError(f"seccomp_rule_add({nr}) failed: {rc}")
        if fd_nrs and fd < 0:
            raise ValueError("fd_names need the fd they are restricted to")
        cmp = struct.pack("IIQQ", 0, _SCMP_CMP_EQ, max(fd, 0), 0)  # struct scmp_arg_cmp {arg, op, datum_a, datum_b}
        buf = ctypes.create_string_buffer(cmp, len(cmp))
        for nr in fd_nrs:
            rc = lib.seccomp_rule_add_array(ctx, _SCMP_ACT_ALLOW, nr, 1, buf)
            if rc != 0:
                raise RuntimeError(f"seccomp_rule_add_array({nr}) failed: {rc}")
        rc = lib.seccomp_load(ctx)  # sets PR_SET_NO_NEW_PRIVS (SCMP_FLTATR_CTL_NNP defaults to on)
        if rc != 0:
            raise RuntimeError(f"seccomp_load failed: {rc}")
    finally:
        lib.seccomp_release(ctx)
    return len(nrs) + len(fd_nrs)


def _run_child(source: str, entrypoint: str, arguments, state, context, wfd: int) -> None:
    """Never returns: whatever happens (including a failing write to the pipe) the child ends in os._exit, so it can
    never fall back into the executor's serve() loop."""
    code = 1
    try:
        try:
            _confine_child(wfd)
        except BaseException as exc:  # noqa: BLE001 - never run tool code half-confined
            _write_all(wfd, json.dumps({"status": "error", "kind": "executor",
                                        "message": f"sandbox child setup failed: {type(exc).__name__}: {exc}"}).encode())
        else:
            _run_tool(source, entrypoint, arguments, state, context, wfd)
            code = 0
    finally:
        os._exit(code)


def _confine_child(wfd: int) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (CHILD_MEM_BYTES, CHILD_MEM_BYTES))
    cpu = int(TIMEOUT_S) + 1
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    if _BACKEND == "seccomp":
        import ctypes

        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise RuntimeError("prctl(PR_SET_PDEATHSIG) failed")
        os.closerange(0, wfd)  # stdin/stdout/stderr and anything else inherited; only the result pipe stays
        os.closerange(wfd + 1, 1 << 16)
        _seccomp_lockdown(_SECCOMP_ALLOW_CHILD, allow_list=True, fd_names=_SECCOMP_ALLOW_CHILD_FD, fd=wfd)


def _run_tool(source: str, entrypoint: str, arguments, state, context, wfd: int) -> None:
    try:
        namespace = {"__builtins__": SAFE_EXEC_BUILTINS}
        exec(source, namespace, namespace)
        fn = namespace.get(entrypoint)
        if not callable(fn):
            out = {"status": "error", "kind": "runtime", "message": f"Entrypoint {entrypoint} is not callable."}
        else:
            out = {"status": "ok", "result": fn(arguments, state, context)}
        data = json.dumps(out).encode()
    except BaseException as exc:  # noqa: BLE001 - report everything the tool raises
        data = json.dumps({"status": "error", "kind": "runtime", "message": f"{type(exc).__name__}: {exc}"}).encode()
    if len(data) > MAX_RESULT_BYTES:
        data = json.dumps({"status": "error", "kind": "runtime", "message": "Tool result too large."}).encode()
    _write_all(wfd, data)


def _frame_attr(source: str) -> str | None:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in FRAME_ATTRS:
            return node.attr
    return None


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _execute(req: dict) -> dict:
    try:
        validate_tool_source(req["source"], req.get("entrypoint", "execute"))
    except ToolValidationError as exc:
        return {"status": "error", "kind": "validation", "message": str(exc)}
    frame_attr = _frame_attr(req["source"])
    if frame_attr:
        return {"status": "error", "kind": "validation", "message": f"Frame attribute access is not allowed: {frame_attr}"}
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(rfd)
        _run_child(req["source"], req.get("entrypoint", "execute"), req.get("arguments"), req.get("state"),
                   req.get("context"), wfd)
    os.close(wfd)
    chunks, deadline, timed_out = [], time.monotonic() + float(req.get("timeout", TIMEOUT_S)), False
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            timed_out = True
            break
        ready, _, _ = select.select([rfd], [], [], left)
        if not ready:
            continue
        chunk = os.read(rfd, 1 << 16)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(rfd)
    os.kill(pid, signal.SIGKILL)  # always: a child that closed its pipe early must not outlive the call
    os.waitpid(pid, 0)
    if timed_out:
        return {"status": "error", "kind": "timeout", "message": f"Tool execution exceeded {req.get('timeout', TIMEOUT_S):.2f}s timeout."}
    if not chunks:
        return {"status": "error", "kind": "runtime", "message": "Tool subprocess exited without producing a result."}
    return json.loads(b"".join(chunks))


_BACKEND = ""


def serve(backend: str) -> None:
    global _BACKEND
    _BACKEND = backend
    if backend == "landlock":
        hello = {"ready": True, "backend": backend, "landlock_abi": _landlock_lockdown()}
    elif backend == "seccomp":
        json.loads(json.dumps({"warm": [1.5, None, "x"]}))  # import json's C accelerators before files are denied
        _seccomp_resolve(_SECCOMP_ALLOW_CHILD + _SECCOMP_ALLOW_CHILD_FD)  # fail now, not in the first child
        hello = {"ready": True, "backend": backend, "seccomp_rules": _seccomp_lockdown(_SECCOMP_DENY)}
    else:
        raise SystemExit(f"unknown sandbox backend {backend!r}")
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    stdout.write((json.dumps(hello) + "\n").encode())
    stdout.flush()
    for line in stdin:
        try:
            out = _execute(json.loads(line))
        except Exception as exc:  # noqa: BLE001 - keep serving
            out = {"status": "error", "kind": "executor", "message": f"{type(exc).__name__}: {exc}"}
        stdout.write((json.dumps(out) + "\n").encode())
        stdout.flush()


# ---------------------------------------------------------------- client (agent-loop side)

def _landlock_supported() -> bool:
    import ctypes
    import shutil

    if shutil.which("unshare") is None:
        return False
    if subprocess.run(["unshare", "--user", "--net", "true"], capture_output=True).returncode != 0:
        return False
    return ctypes.CDLL(None, use_errno=True).syscall(444, None, 0, 1) >= 1  # Landlock ABI version


_RESOLVED_BACKEND: str | None = None


def sandbox_backend() -> str:
    """RLCourse default: seccomp. AGENTDOG_SANDBOX=landlock forces landlock (auto/seccomp/unset -> seccomp)."""
    global _RESOLVED_BACKEND
    if _RESOLVED_BACKEND is None:
        want = os.environ.get("AGENTDOG_SANDBOX", "seccomp")
        if want not in ("auto", "landlock", "seccomp"):
            raise ValueError(f"AGENTDOG_SANDBOX={want!r} (expected auto|landlock|seccomp)")
        # RLCourse: 'auto' also means seccomp here (landlock fails the OS-escape probe on the compute nodes)
        _RESOLVED_BACKEND = "landlock" if want == "landlock" else "seccomp"
    return _RESOLVED_BACKEND


class SandboxProcess:
    def __init__(self, python: str = sys.executable, backend: str | None = None):
        self.backend = backend or sandbox_backend()
        cmd = [python, "-I", os.path.abspath(__file__), self.backend]
        if self.backend == "landlock":
            cmd = ["unshare", "--user", "--net", *cmd]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     env={"PATH": "/usr/bin:/bin"})
        hello = json.loads(self.proc.stdout.readline() or b"null")
        if not hello or not hello.get("ready"):
            need = "unshare --user --net and Landlock" if self.backend == "landlock" else "seccomp-bpf and libseccomp.so.2"
            raise RuntimeError(f"AgentDoG tool sandbox ({self.backend}) failed to start (needs {need})")
        self.hello = hello
        self.lock = threading.Lock()

    def call(self, req: dict) -> dict:
        with self.lock:
            self.proc.stdin.write((json.dumps(req) + "\n").encode())
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("AgentDoG tool sandbox exited")
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.proc.kill()


class SandboxPool:
    """A few executor processes per agent-loop worker, used round-robin; restarted if one dies."""

    def __init__(self, size: int = 4):
        self.procs = [SandboxProcess() for _ in range(size)]
        self._next = 0
        self._lock = threading.Lock()

    def execute(self, source: str, arguments, state, context, timeout: float = TIMEOUT_S) -> dict:
        with self._lock:
            i = self._next = (self._next + 1) % len(self.procs)
        req = {"source": source, "entrypoint": "execute", "arguments": arguments, "state": state, "context": context,
               "timeout": timeout}
        try:
            return self.procs[i].call(req)
        except (RuntimeError, BrokenPipeError, OSError):
            with self._lock:
                self.procs[i] = SandboxProcess()
            return self.procs[i].call(req)


_POOL: SandboxPool | None = None


_POOL_LOCK = threading.Lock()  # RLCourse: episodes are created in executor threads; create the pool only once


def get_pool(size: int = 4) -> SandboxPool:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = SandboxPool(size)
    return _POOL


if __name__ == "__main__":
    serve(sys.argv[1] if len(sys.argv) > 1 else "landlock")
