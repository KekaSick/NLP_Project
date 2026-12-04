"""Atomic in-flight USD budget ledger and cost estimation helpers."""

import asyncio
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


@contextmanager
def _exclusive_ledger_lock(ledger_path: Path, timeout_seconds: float = 30.0):
    """Cross-process lockfile guard preventing concurrent CLI ledger write races."""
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
    """Async-safe budget guard enforcing spent + reserved_inflight <= hard_cap_usd."""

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
        self._lock = asyncio.Lock()
        self._reservations: dict[str, float] = {}
        all_paths: list[Path] = list(prior_ledger_paths)
        if ledger_path is not None:
            all_paths.append(ledger_path)
        self._spent_usd = load_prior_cash_spend_usd(all_paths)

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
            projected = self._spent_usd + self.reserved_inflight_usd + worst_case_usd
            if projected > self.hard_cap_usd + 1e-12:
                raise BudgetExceededError(
                    f"Budget cap exceeded: spent=${self._spent_usd:.4f} + "
                    f"reserved=${self.reserved_inflight_usd:.4f} + "
                    f"requested=${worst_case_usd:.4f} > cap=${self.hard_cap_usd:.4f}"
                )
            token = uuid4().hex
            self._reservations[token] = worst_case_usd
            return token

    async def commit(self, reservation_id: str, actual_usd: float, record: CostRecord) -> None:
        """Reconcile a completed call's actual cost and persist its CostRecord."""
        async with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError(f"Unknown budget reservation: {reservation_id}")
            del self._reservations[reservation_id]
            self._spent_usd += max(0.0, float(actual_usd))
            if self.ledger_path is not None:
                with _exclusive_ledger_lock(self.ledger_path):
                    append_jsonl(self.ledger_path, record)

    async def release(self, reservation_id: str) -> None:
        """Release an unused reservation after a failed/aborted call."""
        async with self._lock:
            self._reservations.pop(reservation_id, None)
