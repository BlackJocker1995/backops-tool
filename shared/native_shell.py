"""Bounded native Bash execution with Linux filesystem and syscall restrictions.

The launcher applies Landlock before exec; no preexec_fn runs in the threaded
LLM process. Only the private task directory is writable. System programs and
libraries are readable, while caller files and environment are not exposed.
Linux Landlock ABI 3 and libseccomp are required; startup errors abort execution.
"""

from __future__ import annotations

import codecs
import ctypes
import errno
import os
from pathlib import Path
import platform
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class CommandResult:
    output: str
    returncode: int
    exception_info: str = ""


class SandboxUnavailable(RuntimeError):
    """The launcher process could not apply the Landlock and seccomp restrictions."""


class _Output:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.head = ""
        self.tail = ""
        self.length = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def append(self, data: bytes, *, final: bool = False) -> None:
        text = self.decoder.decode(data, final=final)
        self.length += len(text)
        head_limit = self.limit * 2 // 3
        remaining = head_limit - len(self.head)
        if remaining > 0:
            self.head += text[:remaining]
            text = text[remaining:]
        self.tail = (self.tail + text)[-(self.limit - head_limit) :]

    def render(self) -> str:
        if self.length <= self.limit:
            return self.head + self.tail
        return (
            self.head
            + f"\n... [output truncated, {self.length - self.limit} chars dropped] ...\n"
            + self.tail
        )


class NativeShell:
    """Run each command in a fresh Bash process with a private HOME and TMPDIR."""

    def __init__(
        self,
        directory: Path,
        workspace: Path,
        *,
        timeout: float = 60,
        output_limit: int = 8000,
    ) -> None:
        if timeout <= 0 or output_limit < 3:
            raise ValueError(
                "Shell timeout must be positive and output limit at least 3"
            )
        self.directory = directory.resolve()
        self.workspace = workspace.resolve()
        self.timeout = timeout
        self.output_limit = output_limit
        scratch = self.directory / "tmp"
        scratch.mkdir()
        self.env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(scratch),
            "TMPDIR": str(scratch),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def execute(self, command: str) -> CommandResult:
        read_fd, write_fd = os.pipe()
        output = _Output(self.output_limit)
        process = None
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(Path(__file__).resolve()),
                    str(self.directory),
                    str(self.workspace),
                    str(write_fd),
                    command,
                ],
                cwd=self.workspace,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                pass_fds=(write_fd,),
                start_new_session=True,
            )
        finally:
            os.close(write_fd)
            if process is None:
                os.close(read_fd)
        timed_out = False
        try:
            assert process.stdout is not None
            deadline = time.monotonic() + self.timeout
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    for key, _ in selector.select(min(remaining, 0.1)):
                        chunk = os.read(key.fd, 65536)
                        if chunk:
                            output.append(chunk)
                        else:
                            selector.unregister(key.fileobj)
                    # Descendants must not keep running after the command exits.
                    if process.poll() is not None:
                        self._kill_group(process)
                if not timed_out:
                    try:
                        process.wait(timeout=max(0.001, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        timed_out = True
        finally:
            self._kill_group(process)
            process.wait()
            process.stdout.close()
            with os.fdopen(read_fd, "rb") as ready:
                started = ready.read(1) == b"1"
        output.append(b"", final=True)
        rendered = output.render()
        if not started:
            raise SandboxUnavailable(
                f"Native shell isolation startup failed: {rendered}"
            )
        if timed_out:
            return CommandResult(
                rendered, -1, "Command timed out; its process group was terminated."
            )
        return CommandResult(rendered, process.returncode)

    @staticmethod
    def _kill_group(process: subprocess.Popen) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _restrict(directory: Path) -> None:
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("Native shell isolation requires Linux x86_64 or aarch64")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def syscall(number: int, *args) -> int:
        result = libc.syscall(number, *args)
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return result

    if syscall(444, 0, 0, 1) < 3:
        raise RuntimeError("Native shell isolation requires Landlock ABI 3 or newer")

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    # All filesystem actions through ABI 3, including rename and truncate.
    handled = (1 << 15) - 1
    read = (1 << 0) | (1 << 2) | (1 << 3)
    write = handled & ~((1 << 6) | (1 << 9) | (1 << 10) | (1 << 11))
    attr = Ruleset(handled)
    ruleset = syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    try:
        paths = [(directory, write)]
        paths.extend(
            (Path(p), read) for p in ("/usr", "/bin", "/lib", "/lib64", "/etc")
        )
        paths.extend(
            (Path(p), (1 << 1) | (1 << 2))
            for p in ("/dev/null", "/dev/urandom", "/dev/random")
        )
        for path, access in paths:
            if not path.exists():
                continue
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access, fd)
                syscall(445, ruleset, 1, ctypes.byref(rule), 0)
            finally:
                os.close(fd)
        if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
            raise OSError(ctypes.get_errno(), "Unable to set no_new_privs")
        syscall(446, ruleset, 0)
    finally:
        os.close(ruleset)

    # Landlock does not mediate path-based metadata changes or process signals.
    # Deny these and network/namespace access; fchmod on opened files remains
    # available for ordinary atomic editors such as sed -i.
    seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("Unable to create native shell syscall filter")
    try:
        for name in (
            "chmod",
            "fchmodat",
            "fchmodat2",
            "chown",
            "lchown",
            "fchownat",
            "utime",
            "utimes",
            "futimesat",
            "utimensat",
            "setxattr",
            "lsetxattr",
            "removexattr",
            "lremovexattr",
            "kill",
            "tkill",
            "tgkill",
            "pidfd_send_signal",
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
            "socket",
            "socketpair",
            "mount",
            "umount2",
            "unshare",
            "setns",
            "setsid",
            "setpgid",
            "io_uring_setup",
            "open_by_handle_at",
            "name_to_handle_at",
        ):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number < 0:
                raise RuntimeError(f"libseccomp does not recognize syscall {name}")
            result = seccomp.seccomp_rule_add(
                context, 0x00050000 | errno.EPERM, number, 0
            )
            if result:
                raise OSError(-result, f"Unable to restrict syscall {name}")
        result = seccomp.seccomp_load(context)
        if result:
            raise OSError(-result, "Unable to apply native shell syscall filter")
    finally:
        seccomp.seccomp_release(context)


def _main() -> None:
    directory, workspace, ready, command = sys.argv[1:]
    try:
        _restrict(Path(directory))
        os.chdir(workspace)
        os.write(int(ready), b"1")
        os.close(int(ready))
        os.execve(
            "/bin/bash", ["bash", "--noprofile", "--norc", "-c", command], os.environ
        )
    except Exception as exc:
        print(f"Native shell isolation failed: {exc}", file=sys.stderr)
        sys.exit(125)


if __name__ == "__main__":
    _main()
