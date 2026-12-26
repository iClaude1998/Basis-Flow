"""Everything the metrics load: pinned models, checked files, and the source code of VQAScore."""
from __future__ import annotations

import os
import subprocess
import urllib.request
from pathlib import Path

from metrics.common import MODELS, model
from utils.io import sha_file

FILES = {                    # file in the asset folder: (metric, SHA-256, URL)
    "hub/checkpoints/pt_inception-2015-12-05-6726825d.pth": (
        "inception", "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
        "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth"),
    "hub/checkpoints/alexnet-owt-7be5be79.pth": (
        "lpips", "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
        "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"),
    "sac+logos+ava1-l14-linearMSE.pth": (
        "scores", "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0",
        "https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/"
        "6934dd81792f086e613a121dbce43082cb8be85e/sac%2Blogos%2Bava1-l14-linearMSE.pth"),
}
T2V_METRICS = ("https://github.com/linzhiqiu/t2v_metrics", "8deb4e0bbab983654e1f3c3c3de394c5e3f14d25")


def fetch(url, path, sha256):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    if sha_file(path) != sha256:
        raise SystemExit(f"{path} is damaged or not the expected file; delete it and run step=prepare again")


def checkout(url, commit, folder):
    git = ["git", "-C", str(folder)]
    if not (folder / ".git").exists():
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run([*git, "init", "--quiet"], check=True)
    if subprocess.run([*git, "rev-parse", "--quiet", "--verify", "HEAD"], capture_output=True,
                      text=True).stdout.strip() != commit:
        subprocess.run([*git, "fetch", "--quiet", "--depth", "1", url, commit], check=True)
        subprocess.run([*git, "checkout", "--quiet", "FETCH_HEAD"], check=True)


def provide(folder, metrics, download):
    """Fetch what the given metrics load, or only make sure that it is there."""
    folder = Path(folder)
    for name, (metric, sha256, url) in FILES.items():
        if metric in metrics and download:
            print(f"[prepare] {folder / name}", flush=True)
            fetch(url, folder / name, sha256)
        elif metric in metrics and not (folder / name).is_file():
            raise SystemExit(f"{folder / name} is missing; run `python benchmark.py step=prepare`")
    if "vqascore" in metrics and download:
        print(f"[prepare] {folder / 't2v_metrics'}", flush=True)
        checkout(*T2V_METRICS, folder / "t2v_metrics")
    elif "vqascore" in metrics and not (folder / "t2v_metrics" / "t2v_metrics").is_dir():
        raise SystemExit(f"{folder / 't2v_metrics'} is missing; run `python benchmark.py step=prepare`")
    for repo, (_, _, used_by) in MODELS.items():
        if metrics & set(used_by.split()):
            path = model(repo, download)
            if download:
                print(f"[prepare] {repo}: {path}", flush=True)
