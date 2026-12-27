"""File helpers: hashes, and writes that leave either a complete file or none."""
import contextlib
import hashlib
import json
import os
import time
from pathlib import Path


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def retry(action, attempts=5, seconds=3.0):
    """Repeat an action that a shared file system may refuse once in a while."""
    for attempt in range(attempts):
        try:
            return action()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(seconds)


@contextlib.contextmanager
def atomic(path):
    """A temporary path beside ``path``, renamed to ``path`` when the block has written it completely."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    try:
        yield tmp
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text(path, text):
    with atomic(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    line = json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"

    def append():
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
    retry(append)
