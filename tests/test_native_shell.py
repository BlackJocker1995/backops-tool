"""Actual native shell isolation, bounded output, and descendant cleanup."""

import ctypes
import errno
import os
import select
import shlex
import sys
import time

import pytest

from shared.native_shell import NativeShell


@pytest.fixture
def shell(tmp_path):
    root = tmp_path / "task"
    root.mkdir()
    work = root / "work"
    work.mkdir()
    return NativeShell(root, work)


def test_regular_shell_edits_and_private_environment(shell, monkeypatch, tmp_path):
    monkeypatch.setenv("BACKOPS_TEST_SECRET", "caller-only-value")
    monkeypatch.setenv("BASH_ENV", str(tmp_path / "caller-startup.sh"))
    (tmp_path / "caller-startup.sh").write_text("echo CALLER_STARTUP_RAN\n")
    (shell.workspace / "mod.py").write_text("value = 1\n")
    result = shell.execute(
        'sed -i \'s/1/2/\' mod.py; python3 -c "from pathlib import Path; print(Path(\'mod.py\').read_text())"; echo "${BACKOPS_TEST_SECRET-unset}"; printf \'scratch\' > "$TMPDIR/output"; cat "$TMPDIR/output"'
    )
    assert result.returncode == 0
    assert "value = 2" in result.output and "unset" in result.output
    assert "caller-only-value" not in result.output
    assert "CALLER_STARTUP_RAN" not in result.output
    assert (shell.directory / "tmp/output").read_text() == "scratch"


def test_caller_files_and_external_symlinks_cannot_be_read_or_written(shell, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("caller secret\n")
    (shell.workspace / "external").symlink_to(secret)
    for path in [secret, shell.workspace / "external"]:
        quoted = shlex.quote(str(path))
        read = shell.execute("cat " + quoted)
        write = shell.execute("printf 'changed' > " + quoted)
        truncate = shell.execute("truncate -s 0 " + quoted)
        assert read.returncode != 0 and "caller secret" not in read.output
        assert write.returncode != 0 and truncate.returncode != 0
    assert secret.read_text() == "caller secret\n"
    mode = secret.stat().st_mode
    assert shell.execute("chmod 777 " + shlex.quote(str(secret))).returncode != 0
    assert secret.stat().st_mode == mode


def test_network_access_is_denied(shell):
    result = shell.execute("python3 -c 'import socket; socket.socket()'")
    assert result.returncode != 0
    assert "Operation not permitted" in result.output


def test_source_edits_persist_but_shell_variables_and_cwd_do_not(shell):
    result = shell.execute(
        "mkdir nested; cd nested; export TASK_VALUE=persist; echo text > file"
    )
    assert result.returncode == 0
    result = shell.execute('cat nested/file; echo "${TASK_VALUE-unset}"; pwd')
    assert result.returncode == 0
    assert "text\nunset\n" + str(shell.workspace) in result.output


def test_large_unicode_output_preserves_head_and_tail_with_fixed_budget(shell):
    shell.output_limit = 120
    result = shell.execute("python3 -c \"print('HEAD' + '测'*1000000 + 'TAIL')\"")
    assert result.returncode == 0
    assert result.output.startswith("HEAD") and result.output.endswith("TAIL\n")
    assert "output truncated" in result.output
    assert len(result.output) < 210
    assert "\ufffd" not in result.output


def test_empty_and_nonzero_results_are_reported(shell):
    assert shell.execute("true").output == ""
    result = shell.execute("echo diagnostic >&2; exit 7")
    assert result.returncode == 7 and result.output == "diagnostic\n"


def _process_exited(pid):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    descriptor = libc.syscall(
        434, pid, 0
    )  # pidfd_open on the supported Linux architectures
    if descriptor < 0:
        code = ctypes.get_errno()
        if code == errno.ESRCH:
            return True
        raise OSError(code, os.strerror(code))
    try:
        return bool(select.select([descriptor], [], [], 0)[0])
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("timeout", [False, True])
def test_descendants_are_terminated_on_completion_and_timeout(shell, timeout):
    shell.timeout = 0.8 if timeout else 3
    script = "sleep 30 > /dev/null 2>&1 & echo $!; " + (
        "sleep 30" if timeout else "exit 0"
    )
    started = time.monotonic()
    result = shell.execute(script)
    assert time.monotonic() - started < 4
    pid = int(result.output.strip().splitlines()[0])
    for _ in range(30):
        if _process_exited(pid):
            break
        time.sleep(0.01)
    assert _process_exited(pid)
    assert result.returncode == (-1 if timeout else 0)
    assert bool(result.exception_info) == timeout


def test_background_process_cannot_create_a_new_session(shell):
    result = shell.execute("python3 -c 'import os; os.setsid()'")
    assert result.returncode != 0
    assert "Operation not permitted" in result.output


def test_launcher_failure_never_runs_command_without_isolation(shell, monkeypatch):
    marker = shell.workspace / "should-not-exist"
    monkeypatch.setattr(sys, "executable", "/bin/false")
    with pytest.raises(RuntimeError, match="isolation startup failed"):
        shell.execute("echo bad > " + shlex.quote(str(marker)))
    assert not marker.exists()
