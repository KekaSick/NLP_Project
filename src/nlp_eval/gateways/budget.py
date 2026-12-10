"""Atomic in-flight USD budget ledger and cost estimation helpers."""

import asyncio
import json
import os
import time
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from nlp_eval.schemas import CostRecord
from nlp_eval.storage import append_jsonl, read_jsonl


def _is_cash_billed_record(rec: CostRecord) -> bool:
    """Return False for subscription-quota records whose list USD is Pareto-only."""
    if rec.billing_mode == "subscription_quota":
        return False
    # Backwards compatibility for legacy OpenCode Go ledger rows written before billing_mode existed
    if rec.gateway == "opencode" and rec.gateway_reported_usd == 0.0:
        return False
    return True


def _record_cash_usd(rec: CostRecord) -> float:
    if not _is_cash_billed_record(rec):
        return 0.0
    return rec.gateway_reported_usd if rec.gateway_reported_usd is not None else rec.snapshot_usd


def load_prior_cash_spend_usd(ledger_paths: Sequence[Path]) -> float:
    """Sum prior cash-billed USD across JSONL ledgers (deduplicated by resolved path)."""
    seen: set[Path] = set()
    total = 0.0
    for raw_path in ledger_paths:
        resolved = raw_path.resolve()
        if resolved in seen or not raw_path.exists():
            continue
        seen.add(resolved)
        prior = read_jsonl(raw_path, CostRecord)
        total += sum(_record_cash_usd(rec) for rec in prior)
    return total


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID appears alive on this host."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            process_query_limited_info = 0x1000
            handle = kernel32.OpenProcess(process_query_limited_info, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@contextmanager
def _exclusive_ledger_lock(
    ledger_path: Path,
    timeout_seconds: float = 30.0,
    stale_grace_seconds: float = 1.0,
):
    """Cross-process lockfile guard with dead-PID stale lock recovery."""
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, str(os.getpid()).encode("ascii"))
            break
        except FileExistsError as exc:
            try:
                st = lock_path.stat()
                age_s = time.time() - st.st_mtime
                if age_s >= stale_grace_seconds:
                    raw_pid = lock_path.read_text(encoding="ascii").strip()
                    if raw_pid.isdigit() and not _is_pid_alive(int(raw_pid)):
                        lock_path.unlink(missing_ok=True)
                        continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for budget ledger lock: {lock_path}"
                ) from exc
            time.sleep(0.02)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


class BudgetExceededError(RuntimeError):
    """Raised before dispatching a call when spent + reserved would exceed hard_cap_usd."""


def compute_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
) -> float:
    """Compute USD cost from token counts and per-million rates."""
    return (
        (prompt_tokens / 1_000_000.0) * input_usd_per_1m
        + (completion_tokens / 1_000_000.0) * output_usd_per_1m
    )


def compute_worst_case_call_usd(
    max_input_tokens: int,
    max_output_tokens: int,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
) -> float:
    """Compute the worst-case USD cost of one call saturating input and output caps."""
    return compute_usd(
        prompt_tokens=max_input_tokens,
        completion_tokens=max_output_tokens,
        input_usd_per_1m=input_usd_per_1m,
        output_usd_per_1m=output_usd_per_1m,
    )


def compute_estimated_flops(
    non_embedding_active_params: int | None,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    """Estimate inference FLOPs as 2 * N_non_emb_active * (T_in + T_out)."""
    if non_embedding_active_params is None:
        return None
    return 2.0 * float(non_embedding_active_params) * float(prompt_tokens + completion_tokens)


class AtomicBudgetLedger:
    """Async- and cross-process-safe budget guard enforcing spent + reserved <= hard_cap_usd."""

    def __init__(
        self,
        hard_cap_usd: float,
        ledger_path: Path | None = None,
        *,
        prior_ledger_paths: Sequence[Path] = (),
    ) -> None:
        if hard_cap_usd <= 0:
            raise ValueError("hard_cap_usd must be positive")
        self.hard_cap_usd = float(hard_cap_usd)
        self.ledger_path = ledger_path
        self._prior_ledger_paths = list(prior_ledger_paths)
        self._all_ledger_paths: list[Path] = list(prior_ledger_paths)
        if ledger_path is not None:
            self._all_ledger_paths.append(ledger_path)
        self._reservations_path: Path | None = (
            ledger_path.with_suffix(ledger_path.suffix + ".reservations.json")
            if ledger_path is not None
            else None
        )
        self._lock = asyncio.Lock()
        self._reservations: dict[str, float] = {}
        self._ledger_fingerprint: tuple[tuple[str, int, int], ...] = ()
        self._spent_usd = 0.0
        self._refresh_spent_if_changed()

    def _compute_ledger_fingerprint(self) -> tuple[tuple[str, int, int], ...]:
        fp: list[tuple[str, int, int]] = []
        seen: set[Path] = set()
        for p in self._all_ledger_paths:
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            if p.exists():
                st = p.stat()
                fp.append((str(rp), st.st_size, st.st_mtime_ns))
            else:
                fp.append((str(rp), -1, -1))
        return tuple(fp)

    def _refresh_spent_if_changed(self) -> float:
        fp = self._compute_ledger_fingerprint()
        if fp != self._ledger_fingerprint:
            self._spent_usd = load_prior_cash_spend_usd(self._all_ledger_paths)
            self._ledger_fingerprint = fp
        return self._spent_usd

    def _read_shared_reservations(self) -> dict[str, dict[str, float | int]]:
        if self._reservations_path is None or not self._reservations_path.exists():
            return {}
        try:
            raw = json.loads(self._reservations_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        cleaned: dict[str, dict[str, float | int]] = {}
        pruned = False
        for k, v in raw.items():
            if isinstance(v, dict) and "usd" in v:
                pid = int(v["pid"]) if v.get("pid") is not None else None
                if pid is not None and not _is_pid_alive(pid):
                    pruned = True
                    continue
                entry: dict[str, float | int] = {"usd": float(v["usd"])}
                if pid is not None:
                    entry["pid"] = pid
                cleaned[str(k)] = entry
            else:
                cleaned[str(k)] = {"usd": float(v)}
        if pruned:
            self._write_shared_reservations(cleaned)
        return cleaned

    def _write_shared_reservations(self, shared: dict[str, dict[str, float | int]]) -> None:
        if self._reservations_path is None:
            return
        if not shared:
            self._reservations_path.unlink(missing_ok=True)
            return
        self._reservations_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._reservations_path.with_suffix(
            f"{self._reservations_path.suffix}.{os.getpid()}.tmp"
        )
        tmp.write_text(json.dumps(shared), encoding="utf-8")
        os.replace(tmp, self._reservations_path)

    @property
    def spent_usd(self) -> float:
        return self._spent_usd

    @property
    def reserved_inflight_usd(self) -> float:
        return sum(self._reservations.values())

    @property
    def committed_plus_reserved_usd(self) -> float:
        return self._spent_usd + self.reserved_inflight_usd

    async def reserve(self, worst_case_usd: float) -> str:
        """Atomically reserve worst-case spend before dispatching an inference call."""
        if worst_case_usd < 0:
            raise ValueError("worst_case_usd cannot be negative")
        async with self._lock:
            token = uuid4().hex
            if self.ledger_path is not None:
                with _exclusive_ledger_lock(self.ledger_path):
                    spent = self._refresh_spent_if_changed()
                    shared = self._read_shared_reservations()
                    reserved_total = sum(float(item["usd"]) for item in shared.values())
                    projected = spent + reserved_total + worst_case_usd
                    if projected > self.hard_cap_usd + 1e-12:
                        raise BudgetExceededError(
                            f"Budget cap exceeded: spent=${spent:.4f} + "
                            f"reserved=${reserved_total:.4f} + "
                            f"requested=${worst_case_usd:.4f} > cap=${self.hard_cap_usd:.4f}"
                        )
                    shared[token] = {"usd": worst_case_usd, "pid": os.getpid()}
                    self._write_shared_reservations(shared)
                    self._reservations[token] = worst_case_usd
                    return token

            projected = self._spent_usd + self.reserved_inflight_usd + worst_case_usd
            if projected > self.hard_cap_usd + 1e-12:
                raise BudgetExceededError(
                    f"Budget cap exceeded: spent=${self._spent_usd:.4f} + "
                    f"reserved=${self.reserved_inflight_usd:.4f} + "
                    f"requested=${worst_case_usd:.4f} > cap=${self.hard_cap_usd:.4f}"
                )
            self._reservations[token] = worst_case_usd
            return token

    async def commit(self, reservation_id: str, actual_usd: float, record: CostRecord) -> None:
        """Reconcile a completed call's actual cost and persist its CostRecord."""
        async with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError(f"Unknown budget reservation: {reservation_id}")
            del self._reservations[reservation_id]
            if self.ledger_path is not None:
                with _exclusive_ledger_lock(self.ledger_path):
                    shared = self._read_shared_reservations()
                    shared.pop(reservation_id, None)
                    self._write_shared_reservations(shared)
                    append_jsonl(self.ledger_path, record)
                    self._refresh_spent_if_changed()
            else:
                self._spent_usd += max(0.0, float(actual_usd))

    async def release(self, reservation_id: str) -> None:
        """Release an unused reservation after a failed/aborted call."""
        async with self._lock:
            existed = self._reservations.pop(reservation_id, None) is not None
            if existed and self.ledger_path is not None:
                with _exclusive_ledger_lock(self.ledger_path):
                    shared = self._read_shared_reservations()
                    shared.pop(reservation_id, None)
                    self._write_shared_reservations(shared)
