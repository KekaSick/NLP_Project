"""Atomic JSON and JSONL persistence helpers."""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, model: BaseModel) -> None:
    """Atomically write a Pydantic model as pretty-printed UTF-8 JSON."""
    _atomic_write_text(path, model.model_dump_json(indent=2) + "\n")


def read_json(path: Path, model_cls: type[T]) -> T:
    """Read and validate a JSON file into a Pydantic model."""
    return model_cls.model_validate_json(path.read_text(encoding="utf-8"))


def write_jsonl_atomic(path: Path, records: Iterable[BaseModel]) -> None:
    """Atomically write an iterable of Pydantic models as UTF-8 JSONL (streaming)."""
    write_jsonl_lines_atomic(path, (record.model_dump_json() for record in records))


def write_jsonl_lines_atomic(path: Path, lines: Iterable[str]) -> int:
    """Atomically stream pre-serialized JSONL lines to disk without buffering in RAM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                handle.write(line)
                handle.write("\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        return count
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, record: BaseModel) -> None:
    """Append a single validated Pydantic model as one JSONL line with fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = record.model_dump_json() + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path, model_cls: type[T]) -> list[T]:
    """Read and validate all non-empty lines from a UTF-8 JSONL file."""
    if not path.exists():
        return []
    records: list[T] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                records.append(model_cls.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid record at {path}:{line_no}: {exc}") from exc
    return records
