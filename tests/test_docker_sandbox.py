"""Unit tests (mocked Docker CLI) and @pytest.mark.docker integration tests for #4."""

import json
import subprocess
import sys

import pytest

from nlp_eval.sandbox import (
    RESULT_END_MARKER,
    RESULT_START_MARKER,
    DockerSandboxRunner,
    SandboxRequest,
    build_docker_command,
)
from nlp_eval.sandbox.docker_runner import CONTAINER_BOOTSTRAP_SCRIPT

PINNED_PYTHON_IMAGE = (
    "python@sha256:0000000000000000000000000000000000000000000000000000000000000001"
)


def _sentinel(obj: dict[str, object]) -> str:
    return f"noisy print\n{RESULT_START_MARKER}{json.dumps(obj)}{RESULT_END_MARKER}\n"


def test_build_docker_command_enforces_hardening_and_rejects_unpinned_latest() -> None:
    req = SandboxRequest(
        image_ref=PINNED_PYTHON_IMAGE,
        code="def f(): return 1",
        test_code="assert f() == 1",
        memory_limit="2g",
        cpus=1.5,
        pids_limit=128,
        tmpfs_size="256m",
    )
    cmd = build_docker_command(req, "nlp-eval-test")

    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--tmpfs" in cmd
    assert "/tmp:rw,nosuid,size=256m" in cmd
    assert "--memory" in cmd and "2g" in cmd
    assert "--cpus" in cmd and "1.5" in cmd
    assert "--pids-limit" in cmd and "128" in cmd
    assert PINNED_PYTHON_IMAGE in cmd

    with pytest.raises(ValueError, match="@sha256"):
        build_docker_command(
            SandboxRequest(image_ref="python:latest", code="pass"),
            "nlp-eval-bad",
        )


def test_runner_parses_pass_fail_and_separates_infra_errors() -> None:
    calls: list[list[str]] = []

    def fake_pass(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=_sentinel(
                {
                    "status": "pass",
                    "exception_type": None,
                    "stderr_tail": "",
                    "normalized_output": "42",
                    "duration_ms": 11,
                }
            ),
            stderr="",
        )

    res_ok = DockerSandboxRunner(subprocess_run=fake_pass).execute(
        SandboxRequest(image_ref=PINNED_PYTHON_IMAGE, code="x=42")
    )
    assert res_ok.status == "pass"
    assert res_ok.normalized_output == "42"
    assert len(calls) == 1

    # Docker daemon error (exit 125) -> infra_error (never coerced to fail)
    def fake_daemon_err(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 125, stdout="", stderr="daemon not running")

    res_daemon = DockerSandboxRunner(subprocess_run=fake_daemon_err).execute(
        SandboxRequest(image_ref=PINNED_PYTHON_IMAGE, code="x=1")
    )
    assert res_daemon.status == "infra_error"
    assert res_daemon.exception_type == "DockerRuntimeError"
    assert res_daemon.container_exit_code == 125

    # Harness crash / OOM with missing sentinel -> infra_error
    def fake_corrupt(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 137, stdout="", stderr="Killed")

    res_corrupt = DockerSandboxRunner(subprocess_run=fake_corrupt).execute(
        SandboxRequest(image_ref=PINNED_PYTHON_IMAGE, code="x=1")
    )
    assert res_corrupt.status == "infra_error"
    assert res_corrupt.exception_type == "SandboxProtocolError"

    # Malformed JSON inside sentinel -> infra_error
    def fake_bad_json(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"{RESULT_START_MARKER}{{not-json{RESULT_END_MARKER}",
            stderr="",
        )

    res_bad = DockerSandboxRunner(subprocess_run=fake_bad_json).execute(
        SandboxRequest(image_ref=PINNED_PYTHON_IMAGE, code="x=1")
    )
    assert res_bad.status == "infra_error"


def test_runner_timeout_kills_orphan_container_and_returns_timeout() -> None:
    commands_seen: list[list[str]] = []

    def fake_timeout(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands_seen.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = DockerSandboxRunner(subprocess_run=fake_timeout).execute(
        SandboxRequest(image_ref=PINNED_PYTHON_IMAGE, code="while True: pass", timeout_seconds=1.0)
    )
    assert res.status == "timeout"
    assert res.exception_type == "TimeoutError"
    assert len(commands_seen) == 2
    assert commands_seen[1][:3] == ["docker", "rm", "-f"]


def test_bootstrap_script_executes_python_test_and_stdin_stdout_modes() -> None:
    """Exercise the real in-container bootstrap script via local python on benign fixtures."""

    def local_python_runner(
        cmd: list[str],
        *,
        input: str,  # noqa: A002
        capture_output: bool,
        text: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        assert cmd[-2:] == ["-c", CONTAINER_BOOTSTRAP_SCRIPT]
        return subprocess.run(
            [sys.executable, "-c", CONTAINER_BOOTSTRAP_SCRIPT],
            input=input,
            capture_output=capture_output,
            text=text,
            timeout=timeout,
        )

    runner = DockerSandboxRunner(subprocess_run=local_python_runner)

    ok = runner.execute(
        SandboxRequest(
            image_ref=PINNED_PYTHON_IMAGE,
            code="def add(a, b): return a + b",
            test_code="assert add(2, 3) == 5\n__nlp_eval_output__ = add(2, 3)",
        )
    )
    assert ok.status == "pass"
    assert ok.normalized_output == "5"

    syn = runner.execute(SandboxRequest(image_ref=PINNED_PYTHON_IMAGE, code="def broken(:"))
    assert syn.status == "fail"
    assert syn.exception_type == "SyntaxError"

    rt = runner.execute(SandboxRequest(image_ref=PINNED_PYTHON_IMAGE, code="1 / 0"))
    assert rt.status == "fail"
    assert rt.exception_type == "ZeroDivisionError"

    to = runner.execute(
        SandboxRequest(
            image_ref=PINNED_PYTHON_IMAGE,
            code="import time; time.sleep(5)",
            timeout_seconds=0.3,
        )
    )
    assert to.status == "timeout"

    io_ok = runner.execute(
        SandboxRequest(
            image_ref=PINNED_PYTHON_IMAGE,
            mode="stdin_stdout",
            code="n = int(input()); print(n * 2)",
            stdin_data="21\n",
            expected_stdout="42",
        )
    )
    assert io_ok.status == "pass"
    assert io_ok.normalized_output == "42"

    io_wa = runner.execute(
        SandboxRequest(
            image_ref=PINNED_PYTHON_IMAGE,
            mode="stdin_stdout",
            code="print('99')",
            stdin_data="",
            expected_stdout="42",
        )
    )
    assert io_wa.status == "fail"
    assert io_wa.exception_type == "WrongAnswer"


def _docker_daemon_available() -> bool:
    try:
        proc = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=5.0)
        return proc.returncode == 0
    except OSError:
        return False


@pytest.mark.docker
def test_live_docker_sandbox_scenarios() -> None:
    if not _docker_daemon_available():
        pytest.skip("Docker Desktop daemon is not running")

    runner = DockerSandboxRunner()
    image = "python:3.12-slim"

    # Passing program
    ok = runner.execute(
        SandboxRequest(
            image_ref=image,
            code="def add(a, b): return a + b",
            test_code="assert add(2, 3) == 5\n__nlp_eval_output__ = add(2, 3)",
            require_pinned_digest=False,
        )
    )
    assert ok.status == "pass"
    assert ok.normalized_output == "5"

    # SyntaxError
    syn = runner.execute(
        SandboxRequest(image_ref=image, code="def bad(:", require_pinned_digest=False)
    )
    assert syn.status == "fail"
    assert syn.exception_type == "SyntaxError"

    # Runtime exception
    rt = runner.execute(
        SandboxRequest(image_ref=image, code="1 / 0", require_pinned_digest=False)
    )
    assert rt.status == "fail"
    assert rt.exception_type == "ZeroDivisionError"

    # Infinite loop -> timeout
    to = runner.execute(
        SandboxRequest(
            image_ref=image,
            code="while True: pass",
            timeout_seconds=1.5,
            require_pinned_digest=False,
        )
    )
    assert to.status == "timeout"

    # Outbound network blocked by --network=none
    net = runner.execute(
        SandboxRequest(
            image_ref=image,
            code="import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)",
            require_pinned_digest=False,
        )
    )
    assert net.status == "fail"

    # stdin/stdout competitive mode
    io_ok = runner.execute(
        SandboxRequest(
            image_ref=image,
            mode="stdin_stdout",
            code="n = int(input()); print(n * 2)",
            stdin_data="21\n",
            expected_stdout="42",
            require_pinned_digest=False,
        )
    )
    assert io_ok.status == "pass"
    assert io_ok.normalized_output == "42"

    # Simulated container/harness failure -> infra_error (not fail)
    infra = runner.execute(
        SandboxRequest(
            image_ref="nonexistent-nlp-eval-image-0000:never",
            code="pass",
            require_pinned_digest=False,
        )
    )
    assert infra.status == "infra_error"
    assert infra.container_exit_code == 125
