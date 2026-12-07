"""Small file helpers: hashing and crash-safe JSON / JSONL writes."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def sha_file(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path, text, retries=5, sleep=3.0):
    """Write through a temporary file and rename, retrying on a shared-filesystem hiccup."""
    path = Path(path)
    for attempt in range(retries):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".tmp{os.getpid()}")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(sleep)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def append_jsonl(path, obj, retries=5, sleep=3.0):
    line = json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n"
    for attempt in range(retries):
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(sleep)
