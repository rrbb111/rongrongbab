from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


class AgentMonitor:
    """Append-only local JSONL audit log for the technician agent."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.input_price = float(os.getenv("AGENT_INPUT_PRICE_PER_MILLION", "0"))
        self.output_price = float(os.getenv("AGENT_OUTPUT_PRICE_PER_MILLION", "0"))

    @staticmethod
    def new_id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:12]}"

    def estimated_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.input_price <= 0 and self.output_price <= 0:
            return None
        return round(
            input_tokens * self.input_price / 1_000_000
            + output_tokens * self.output_price / 1_000_000,
            8,
        )

    def write(self, event: str, **payload: Any) -> None:
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "event": event,
            **payload,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


class Timer:
    def __enter__(self) -> "Timer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.seconds = round(time.perf_counter() - self.started, 4)
