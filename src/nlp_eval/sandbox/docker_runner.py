"""Isolated Linux Docker sandbox runner (SandboxRequest -> SandboxResult)."""

import json
import subprocess
import time
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from nlp_eval.schemas import SandboxResult

RESULT_START_MARKER = "__NLP_EVAL_RESULT_START__"
RESULT_END_MARKER = "__NLP_EVAL_RESULT_END__"

# Plain (non-f-string) script executed inside the isolated container.
# Reads a JSON SandboxRequest payload from stdin, runs untrusted code in a child
# process under /tmp, and emits a sentinel-framed JSON result on stdout.
CONTAINER_BOOTSTRAP_SCRIPT = """
import json, os, subprocess, sys, tempfile, time, traceback

START = "__NLP_EVAL_RESULT_START__"
END = "__NLP_EVAL_RESULT_END__"
INNER_S = "__INNER_S__"
INNER_E = "__INNER_E__"


def emit(obj):
    sys.stdout.write("\\n" + START + json.dumps(obj, ensure_ascii=False) + END + "\\n")
    sys.stdout.flush()


job = {}
try:
    job = json.loads(sys.stdin.read())
    mode = job["mode"]
    code = job["code"]
    test_code = job.get("test_code") or ""
    stdin_data = job.get("stdin_data")
    expected_stdout = job.get("expected_stdout")
    timeout = float(job.get("timeout_seconds", 10.0))
    tmp_base = "/tmp" if os.path.isdir("/tmp") else None

    with tempfile.TemporaryDirectory(dir=tmp_base) as workdir:
        if mode == "python_test":
            script_path = os.path.join(workdir, "run_case.py")
            driver = "\\n".join(
                [
                    "import json, sys, traceback",
                    "ns = {}",
                    "try:",
                    f"    exec(compile({code!r}, 'candidate.py', 'exec'), ns)",
                    f"    exec(compile({test_code!r}, 'test_case.py', 'exec'), ns)",
                    "    out = ns.get('__nlp_eval_output__', None)",
                    "    payload = {'ok': True, 'out': None if out is None else repr(out)}",
                    "    msg = json.dumps(payload, ensure_ascii=False)",
                    f"    print({INNER_S!r} + msg + {INNER_E!r})",
                    "except BaseException as exc:",
                    "    tb = traceback.format_exc()",
                    "    out = ns.get('__nlp_eval_output__', None)",
                    "    out_repr = None if out is None else repr(out)",
                    "    payload = {",
                    "        'ok': False,",
                    "        'exc': type(exc).__name__,",
                    "        'tb': tb[-2000:],",
                    "        'out': out_repr,",
                    "    }",
                    "    msg = json.dumps(payload, ensure_ascii=False)",
                    f"    print({INNER_S!r} + msg + {INNER_E!r})",
                    "    sys.exit(1)",
                ]
            )
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(driver)
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, script_path],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            dur = int((time.perf_counter() - t0) * 1000)
            combined = proc.stdout or ""
            if INNER_S in combined and INNER_E in combined:
                inner_raw = combined.split(INNER_S, 1)[1].split(INNER_E, 1)[0]
                inner = json.loads(inner_raw)
                if inner.get("ok"):
                    emit(
                        {
                            "status": "pass",
                            "exception_type": None,
                            "stderr_tail": (proc.stderr or "")[-2000:],
                            "normalized_output": inner.get("out"),
                            "duration_ms": dur,
                        }
                    )
                else:
                    emit(
                        {
                            "status": "fail",
                            "exception_type": inner.get("exc"),
                            "stderr_tail": (inner.get("tb") or proc.stderr or "")[-2000:],
                            "normalized_output": inner.get("out"),
                            "duration_ms": dur,
                        }
                    )
            else:
                emit(
                    {
                        "status": "fail",
                        "exception_type": "ProcessExitError",
                        "stderr_tail": (proc.stderr or combined)[-2000:],
                        "normalized_output": None,
                        "duration_ms": dur,
                    }
                )
        elif mode == "stdin_stdout":
            script_path = os.path.join(workdir, "solution.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(code)
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, script_path],
                input=stdin_data or "",
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            dur = int((time.perf_counter() - t0) * 1000)
            norm_out = (proc.stdout or "").strip()
            if proc.returncode != 0:
                err_tail = (proc.stderr or "")[-2000:]
                exc_name = "RuntimeError"
                for line in reversed(err_tail.splitlines()):
                    if ":" in line and line.split(":", 1)[0].strip().isidentifier():
                        exc_name = line.split(":", 1)[0].strip()
                        break
                emit(
                    {
                        "status": "fail",
                        "exception_type": exc_name,
                        "stderr_tail": err_tail,
                        "normalized_output": norm_out,
                        "duration_ms": dur,
                    }
                )
            elif expected_stdout is not None and norm_out != expected_stdout.strip():
                diff_msg = f"Expected {expected_stdout.strip()!r}, got {norm_out!r}"[-2000:]
                emit(
                    {
                        "status": "fail",
                        "exception_type": "WrongAnswer",
                        "stderr_tail": diff_msg,
                        "normalized_output": norm_out,
                        "duration_ms": dur,
                    }
                )
            else:
                emit(
                    {
                        "status": "pass",
                        "exception_type": None,
                        "stderr_tail": (proc.stderr or "")[-2000:],
                        "normalized_output": norm_out,
                        "duration_ms": dur,
                    }
                )
        else:
            emit(
                {
                    "status": "infra_error",
                    "exception_type": "InvalidSandboxMode",
                    "stderr_tail": f"Unknown mode: {mode}",
                    "normalized_output": None,
                    "duration_ms": 0,
                }
            )
except subprocess.TimeoutExpired:
    emit(
        {
            "status": "timeout",
            "exception_type": "TimeoutError",
            "stderr_tail": "Execution timed out",
            "normalized_output": None,
            "duration_ms": int(float(job.get("timeout_seconds", 10.0)) * 1000),
        }
    )
except BaseException as exc:
    emit(
        {
            "status": "infra_error",
            "exception_type": type(exc).__name__,
            "stderr_tail": traceback.format_exc()[-2000:],
            "normalized_output": None,
            "duration_ms": 0,
        }
    )
"""


@dataclass(frozen=True)
class SandboxRequest:
    image_ref: str
    code: str
    mode: Literal["python_test", "stdin_stdout"] = "python_test"
    test_code: str = ""
    stdin_data: str | None = None
    expected_stdout: str | None = None
    timeout_seconds: float = 10.0
    memory_limit: str = "4g"
    cpus: float = 2.0
    pids_limit: int = 256
    tmpfs_size: str = "512m"
    require_pinned_digest: bool = True


def validate_image_ref(image_ref: str, *, require_pinned_digest: bool) -> None:
    """Reject unpinned image tags (e.g., ':latest') when require_pinned_digest is enabled."""
    if not image_ref or not image_ref.strip():
        raise ValueError("image_ref must be non-empty")
    if not require_pinned_digest:
        return
    if "@sha256:" not in image_ref:
        raise ValueError(
            f"Docker image must be pinned by @sha256 digest in locked mode, got {image_ref!r}"
        )
    _, digest = image_ref.split("@sha256:", 1)
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"Invalid @sha256 digest in image_ref: {image_ref!r}")


def build_docker_command(request: SandboxRequest, container_name: str) -> list[str]:
    """Construct the hardened docker run command for a SandboxRequest."""
    validate_image_ref(request.image_ref, require_pinned_digest=request.require_pinned_digest)
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,nosuid,size={request.tmpfs_size}",
        "--memory",
        request.memory_limit,
        "--cpus",
        str(request.cpus),
        "--pids-limit",
        str(request.pids_limit),
        "--entrypoint",
        "",
        "-e",
        "HOME=/tmp",
        "-e",
        "MPLCONFIGDIR=/tmp/mpl",
        "-e",
        "MPLBACKEND=Agg",
        "-e",
        "XDG_CACHE_HOME=/tmp/.cache",
        request.image_ref,
        "python3",
        "-c",
        CONTAINER_BOOTSTRAP_SCRIPT,
    ]


def _parse_sentinel_result(
    stdout: str, stderr: str, exit_code: int, elapsed_ms: int
) -> SandboxResult:
    if exit_code in (125, 126, 127):
        return SandboxResult(
            status="infra_error",
            exception_type="DockerRuntimeError",
            stderr_tail=(stderr or stdout)[-2000:],
            normalized_output=None,
            duration_ms=elapsed_ms,
            container_exit_code=exit_code,
        )
    if RESULT_START_MARKER not in stdout or RESULT_END_MARKER not in stdout:
        return SandboxResult(
            status="infra_error",
            exception_type="SandboxProtocolError",
            stderr_tail=(stderr or stdout)[-2000:],
            normalized_output=None,
            duration_ms=elapsed_ms,
            container_exit_code=exit_code,
        )
    raw_json = stdout.split(RESULT_START_MARKER, 1)[1].split(RESULT_END_MARKER, 1)[0]
    try:
        parsed = json.loads(raw_json)
        return SandboxResult(
            status=parsed["status"],
            exception_type=parsed.get("exception_type"),
            stderr_tail=str(parsed.get("stderr_tail") or "")[-2000:],
            normalized_output=parsed.get("normalized_output"),
            duration_ms=int(parsed.get("duration_ms", elapsed_ms)),
            container_exit_code=exit_code,
        )
    except Exception as exc:
        return SandboxResult(
            status="infra_error",
            exception_type=type(exc).__name__,
            stderr_tail=f"Malformed sandbox JSON: {exc} | raw={raw_json[:300]}",
            normalized_output=None,
            duration_ms=elapsed_ms,
            container_exit_code=exit_code,
        )


class DockerSandboxRunner:
    """Executes untrusted Python code and tests inside hardened Linux Docker containers."""

    def __init__(self, *, subprocess_run=subprocess.run) -> None:
        self._run = subprocess_run

    def execute(self, request: SandboxRequest) -> SandboxResult:
        container_name = f"nlp-eval-{uuid4().hex[:12]}"
        cmd = build_docker_command(request, container_name)
        payload = json.dumps(
            {
                "mode": request.mode,
                "code": request.code,
                "test_code": request.test_code,
                "stdin_data": request.stdin_data,
                "expected_stdout": request.expected_stdout,
                "timeout_seconds": request.timeout_seconds,
            },
            ensure_ascii=False,
        )
        host_timeout = request.timeout_seconds + 5.0
        started = time.perf_counter()
        try:
            proc = self._run(
                cmd,
                input=payload,
                capture_output=True,
                text=True,
                timeout=host_timeout,
            )
        except subprocess.TimeoutExpired:
            self._force_remove_container(container_name)
            return SandboxResult(
                status="timeout",
                exception_type="TimeoutError",
                stderr_tail=(
                    f"Container {container_name} exceeded {request.timeout_seconds}s timeout"
                ),
                normalized_output=None,
                duration_ms=int((time.perf_counter() - started) * 1000),
                container_exit_code=124,
            )
        except OSError as exc:
            return SandboxResult(
                status="infra_error",
                exception_type=type(exc).__name__,
                stderr_tail=f"Failed to launch docker CLI: {exc}",
                normalized_output=None,
                duration_ms=int((time.perf_counter() - started) * 1000),
                container_exit_code=-1,
            )

        elapsed_ms = max(0, int((time.perf_counter() - started) * 1000))
        return _parse_sentinel_result(
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            exit_code=int(proc.returncode),
            elapsed_ms=elapsed_ms,
        )

    def _force_remove_container(self, container_name: str) -> None:
        try:
            self._run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10.0,
            )
        except Exception:
            return
