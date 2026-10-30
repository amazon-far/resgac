"""Wire protocol shared by the orchestrator, the sim runner and the inference driver.

Standard library only: this module is imported by all three processes, which
run in different Python environments.

- Commands travel orchestrator -> child as JSON lines on the child's stdin.
- Events travel child -> orchestrator as JSON lines appended to a per-process
  file in the run directory (``events_<source>.jsonl``). Every event carries a
  wall-clock timestamp ``t`` from ``time.time()``; all processes run on one host,
  so the timestamps share a clock and are what the analysis aligns on.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Callable


class EventLog:
    """Append-only JSON-lines event writer, safe to call from any thread."""

    def __init__(self, path: Path, source: str):
        self._file = open(path, "a", buffering=1)  # noqa: SIM115 -- closed in close()
        self._source = source
        self._lock = threading.Lock()

    def emit(self, event: str, **data) -> None:
        record = {"t": time.time(), "src": self._source, "event": event, **data}
        line = json.dumps(record, default=_to_jsonable)
        with self._lock:
            self._file.write(line + "\n")

    def close(self) -> None:
        with self._lock:
            self._file.close()


def start_command_reader(handler: Callable[[dict], None], stream=None) -> threading.Thread:
    """Read JSON-line commands from ``stream`` (default stdin) in a daemon thread.

    Calls ``handler(command)`` for each line. A closed stream is delivered as
    ``{"cmd": "eof"}`` so the child can shut down if the orchestrator dies.
    """
    stream = stream if stream is not None else sys.stdin

    def _loop():
        for raw in stream:
            raw = raw.strip()
            if not raw:
                continue
            try:
                command = json.loads(raw)
            except json.JSONDecodeError:
                command = {"cmd": "invalid", "raw": raw}
            handler(command)
        handler({"cmd": "eof"})

    thread = threading.Thread(target=_loop, name="sim2sim-commands", daemon=True)
    thread.start()
    return thread


def read_events(path: Path, offset: int = 0) -> tuple[list[dict], int]:
    """Read complete event lines from ``path`` starting at byte ``offset``.

    Returns the parsed events and the new offset. A trailing partial line is
    left for the next call.
    """
    if not path.exists():
        return [], offset
    with open(path, "rb") as f:
        f.seek(offset)
        chunk = f.read()
    end = chunk.rfind(b"\n")
    if end < 0:
        return [], offset
    events = [json.loads(line) for line in chunk[: end + 1].splitlines() if line.strip()]
    return events, offset + end + 1


def _to_jsonable(value):
    """Fallback JSON encoder for numpy scalars/arrays without importing numpy."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)
