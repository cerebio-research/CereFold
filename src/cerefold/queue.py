"""Lightweight thread-safe task queue backed by a plain JSON state file."""
from __future__ import annotations

import json
from pathlib import Path
import threading

from .common import now, write_json
from .config import seeds_for_model


class Queue:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._tasks: dict[tuple[str, str, int], dict] = {}
        if self.path.is_file():
            for row in json.loads(self.path.read_text()):
                key = (row["model"], row["complex_id"], int(row["seed"]))
                self._tasks[key] = dict(row, seed=int(row["seed"]))

    def _save(self) -> None:
        # Preserve the protocol's seed order across restarts.
        write_json(self.path, list(self._tasks.values()))

    def initialize(self, models, ids, seeds) -> None:
        with self._lock:
            ts = now()
            for model in models:
                for cid in sorted(ids):
                    for seed in seeds_for_model(seeds, model):
                        key = (model, cid, int(seed))
                        if key not in self._tasks:
                            self._tasks[key] = {
                                "model": model,
                                "complex_id": cid,
                                "seed": int(seed),
                                "state": "pending",
                                "device": None,
                                "updated": ts,
                                "error": None,
                            }
            for row in self._tasks.values():
                if row["state"] in ("running", "failed"):
                    row["state"] = "pending"
                    row["device"] = None
            self._save()

    def claim(self, model: str, device: str) -> dict | None:
        with self._lock:
            for row in self._tasks.values():
                if row["model"] == model and row["state"] == "pending":
                    row["state"] = "running"
                    row["device"] = device
                    row["updated"] = now()
                    row["error"] = None
                    self._save()
                    return dict(row)
            return None

    def finish(self, task: dict, state: str, error: str | None = None) -> None:
        if state not in ("done", "oom", "failed"):
            raise ValueError(state)
        with self._lock:
            ts = now()
            if state == "oom":
                for row in self._tasks.values():
                    if row["model"] == task["model"] and row["complex_id"] == task["complex_id"]:
                        row["state"] = "oom"
                        row["updated"] = ts
                        row["error"] = error
            else:
                key = (task["model"], task["complex_id"], int(task["seed"]))
                row = self._tasks.get(key)
                if row is not None and row["state"] != "oom":
                    row["state"] = state
                    row["updated"] = ts
                    row["error"] = error
            self._save()

    def rows(self, model: str | None = None) -> list[dict]:
        with self._lock:
            return [
                dict(self._tasks[k])
                for k in sorted(self._tasks)
                if model is None or self._tasks[k]["model"] == model
            ]

    def reset(self, task: dict) -> None:
        with self._lock:
            key = (task["model"], task["complex_id"], int(task["seed"]))
            row = self._tasks.get(key)
            if row is not None and row["state"] != "oom":
                row["state"] = "pending"
                row["updated"] = now()
                self._save()
