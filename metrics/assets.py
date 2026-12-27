"""Everything the metrics load, checked: their environments, pinned files and models, and the source of VQAScore."""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from metrics.common import FILES, MODELS, model
from utils.io import sha_file

REQUIREMENTS = {"main": "requirements.txt", "metrics": "metrics/requirements/metrics.txt",
                "judges": "metrics/requirements/judges.txt"}
CHECK = """import importlib.metadata, json, sys
for name, version in json.loads(sys.argv[1]).items():
    try:
        found = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        found = "not installed"
    if found != version:
        print(f"{name}=={version} ({found})")"""


def check_environment(name, python, metrics):
    """Stop unless an environment holds the package versions that are part of its metrics' results."""
    packages = {}
    for metric in metrics:
        packages.update(importlib.import_module(f"metrics.{metric}").PACKAGES)
    try:
        found = subprocess.run([python, "-c", CHECK, json.dumps(packages)], capture_output=True, text=True)
        wrong = ", ".join(found.stdout.split("\n")[:-1]) if found.returncode == 0 else found.stderr.strip()[-300:]
    except OSError as error:
        wrong = str(error)
    if wrong:
        raise SystemExit(f"the environment of {', '.join(metrics)} ({python}) is not the one of {REQUIREMENTS[name]}. "
                         f"Needed: {wrong}")


def fetch(url, path, sha256):
    """Make sure that ``path`` is the expected file; download it if it is missing."""
    path = Path(path)
    if path.is_file():
        if sha_file(path) != sha256:
            raise SystemExit(f"{path} is damaged or another file (its SHA-256 is not {sha256}). Delete it and start "
                             "again: it is downloaded anew")
        return path
    print(f"[assets] downloading {url}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part{os.getpid()}")
    try:
        with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 20)
        if sha_file(part) != sha256:
            raise SystemExit(f"{url} did not give the expected file (SHA-256 {sha256}); try again")
        os.replace(part, path)
    except OSError as error:                              # no connection, no such file, disk full
        raise SystemExit(f"{url} could not be downloaded ({error}). On a machine without internet access, put the file "
                         f"at {path}") from None
    finally:
        part.unlink(missing_ok=True)
    return path


def checkout(url, commit, folder):
    git = ["git", "-C", str(folder)]
    if not (folder / ".git").exists():
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run([*git, "init", "--quiet"], check=True)
    if subprocess.run([*git, "rev-parse", "--quiet", "--verify", "HEAD"], capture_output=True,
                      text=True).stdout.strip() != commit:
        subprocess.run([*git, "fetch", "--quiet", "--depth", "1", url, commit], check=True)
        subprocess.run([*git, "checkout", "--quiet", "FETCH_HEAD"], check=True)


def provide(folder, metrics, prepare):
    """Make sure that everything the given metrics load is there.

    Missing files of FILES (92 to 245 MB) are downloaded at once.  The Hugging Face models and the source of VQAScore
    are downloaded by step=prepare only (``prepare``)."""
    folder, metrics = Path(folder), set(metrics)
    for name, (metric, sha256, url) in FILES.items():
        if metric in metrics:
            fetch(url, folder / name, sha256)
    if "vqascore" in metrics:
        from metrics.vqascore import SOURCE
        if prepare:
            checkout(*SOURCE, folder / "t2v_metrics")
        elif not (folder / "t2v_metrics" / "t2v_metrics").is_dir():
            raise SystemExit(f"{folder / 't2v_metrics'} is missing; run step=prepare with the same preset")
    for repo, (_, _, used_by) in MODELS.items():
        if metrics & set(used_by.split()):
            if prepare:
                print(f"[assets] {repo}", flush=True)
            model(repo, prepare)
