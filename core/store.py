"""
core/store.py
One JSON file as live state: read it any time, write it any time.

- get()              -> a copy of the current state (re-reads the file if it changed on disk)
- await update(fn)   -> fn(state) mutates it; saved atomically; safe under concurrency
- await set("a.b", v)-> dotted-path shortcut for update

Hand-editing the file while the server runs works: the next get()/update()
notices the new mtime and reloads. If your edit is invalid JSON, the last good
state stays in memory, a copy of the bad file is kept as *.bad-<ts>.json, and
the next write replaces it with good data.

Structure lives in DEFAULT_STATE below. Keys added there later are merged into
an existing file automatically, so growing the structure never breaks old files.
"""

import asyncio
import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.log import log_error

# ── The structure — edit this as it grows ─────────────────────────────────────

DEFAULT_STATE: dict = {
    "version": 1,
    "stats": {
        "happy":   .5,
        "sad":     .1,
        "horny":   .5,
        "excited": .25,
        "afraid":  .125,
    },
    "last_exchange": {},
}

STATE_PATH = Path(os.getenv("DATA_DIR", "./data")) / "gizmo_state.json"


# ── Implementation ────────────────────────────────────────────────────────────

def _merge_defaults(data: dict, defaults: dict) -> dict:
    """Fill in missing keys (recursively) without touching existing values."""
    for k, v in defaults.items():
        if k not in data:
            data[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(data[k], dict):
            _merge_defaults(data[k], v)
    return data


class JsonStore:

    def __init__(self, path, default: dict):
        self.path = Path(path)
        self.default = default
        self._lock = asyncio.Lock()
        self._mtime = 0.0
        self._data: dict = {}
        self._load_initial()

    # -- reading --

    def _read_file(self) -> dict:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON root must be an object")
        return data

    def _backup_bad(self) -> None:
        try:
            bad = self.path.with_name(f"{self.path.stem}.bad-{int(time.time())}.json")
            bad.write_bytes(self.path.read_bytes())
        except Exception:
            pass

    def _load_initial(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = None
        if self.path.exists():
            try:
                data = self._read_file()
            except Exception as e:
                log_error("Store", f"{self.path.name} unreadable at startup, using defaults", exc=e)
                self._backup_bad()
        self._data = _merge_defaults(data or {}, self.default)
        self._write()   # creates the file on first run, persists merged defaults

    def _refresh(self) -> None:
        """Reload if the file changed on disk since we last touched it."""
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            self._write()   # deleted while running — recreate from memory
            return
        if mtime == self._mtime:
            return
        try:
            self._data = _merge_defaults(self._read_file(), self.default)
        except Exception as e:
            log_error("Store", f"{self.path.name} edited into invalid JSON, keeping last good state", exc=e)
            self._backup_bad()
        self._mtime = mtime

    def get(self) -> dict:
        """A copy of the current state. Mutating it does NOT save — use update()."""
        self._refresh()
        return copy.deepcopy(self._data)

    # -- writing --

    def _write(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)   # atomic: readers never see a half-written file
        self._mtime = self.path.stat().st_mtime

    async def update(self, fn: Callable[[dict], Optional[dict]]) -> dict:
        """fn receives the live state and mutates it (or returns a replacement dict)."""
        async with self._lock:
            self._refresh()
            result = fn(self._data)
            if isinstance(result, dict):
                self._data = result
            self._write()
            return copy.deepcopy(self._data)

    async def set(self, dotted_path: str, value: Any) -> dict:
        """await store.set("stats.happy", 0.8) — creates intermediate dicts as needed."""
        keys = dotted_path.split(".")

        def _apply(d: dict) -> None:
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = value

        return await self.update(_apply)


state = JsonStore(STATE_PATH, DEFAULT_STATE)