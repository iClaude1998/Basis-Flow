"""Everything the metrics load, pinned and checked: Python environments, files, models and the source of VQAScore."""
import importlib
import json
import shutil
import subprocess
import sys
import types
import urllib.request
from fnmatch import fnmatch
from pathlib import Path

from utils.io import atomic, sha_file

REQUIREMENTS = {"main": "requirements.txt", "metrics": "metrics/requirements/metrics.txt",
                "judges": "metrics/requirements/judges.txt"}
FILES = {                    # file in the asset folder: (metric, SHA-256, URL); small, downloaded on first use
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
MODELS = {                   # Hugging Face repository: (revision, files that are used, metrics that use it)
    "openai/clip-vit-large-patch14-336": (
        "ce19dc912ca5cd21c8a653c79e251e808ccabcd1", ["*.json", "*.txt", "pytorch_model.bin"], "clip vqascore"),
    "openai/clip-vit-large-patch14": (
        "32bd64288804d66eefd0ccbe215aa642df71cc41", ["*.json", "*.txt", "model.safetensors"], "scores"),
    "yuvalkirstain/PickScore_v1": (
        "a4e4367c6dfa7288a00c550414478f865b875800", ["*.json", "*.txt", "model.safetensors"], "scores"),
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K": (
        "1c2b8495b28150b8a4922ee1c8edee224c284c0c", ["*.json", "*.txt"], "scores"),
    "xswu/HPSv2": (
        "697403c78157020a1ae59d23f111aa58ced35b0a", ["HPS_v2_compressed.pt"], "scores"),
    "THUDM/ImageReward": (
        "5736be03b2652728fb87788c9797b0570450ab72", ["ImageReward.pt", "med_config.json"], "scores"),
    "bert-base-uncased": (
        "86b5e0934494bd15c9632b12f734a8a67f723594", ["config.json", "tokenizer*", "vocab.txt"], "scores"),
    "zhiqiulin/clip-flant5-xxl": (
        "89bad6fffe1126b24d4360c1e1f69145eb6103aa", ["*.json", "*.model", "pytorch_model*"], "vqascore"),
    "google/flan-t5-xxl": (
        "ae7c9136adc7555eeccc78cdd960dfd60fb346ce", ["config.json", "tokenizer*", "special*", "*.model"], "vqascore"),
    "CodeGoat24/UnifiedReward-qwen-7b": (
        "7906fa68b36c4b0b42122e3a4c3a8ef93d7210a7", ["*.json", "*.txt", "*.safetensors"], "unifiedreward"),
    "google/gemma-4-31B-it": (
        "842da3794eaa0b77d5f08bae87a17459d91ff475", ["*.json", "*.jinja", "*.safetensors"], "terravis"),
}
VERSIONS = """import importlib.metadata, json, sys
for name, version in json.loads(sys.argv[1]).items():
    try:
        found = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        found = "not installed"
    if found != version:
        print(f"{name}=={version} ({found})")"""


def check_environment(name, python, metrics):
    """Stop unless the environment has the package versions that these metrics are defined with."""
    packages = {k: v for m in metrics for k, v in importlib.import_module(f"metrics.{m}").PACKAGES.items()}
    try:
        found = subprocess.run([python, "-c", VERSIONS, json.dumps(packages)], capture_output=True, text=True)
        wrong = ", ".join(found.stdout.splitlines()) if found.returncode == 0 else found.stderr.strip()[-300:]
    except OSError as error:
        wrong = str(error)
    if wrong:
        raise SystemExit(f"the environment of {', '.join(metrics)} ({python}) is not the one of {REQUIREMENTS[name]}. "
                         f"Needed: {wrong}")


# ---------------------------------------------------------------------- downloads
def fetch(url, path, sha256):
    """Make sure that ``path`` is the expected file; download it if it is missing."""
    path = Path(path)
    if path.is_file():
        if sha_file(path) != sha256:
            raise SystemExit(f"{path} is damaged or another file (its SHA-256 is not {sha256}). Delete it and start "
                             "again: it is downloaded anew")
        return path
    print(f"[assets] downloading {url}", flush=True)
    try:
        with atomic(path) as tmp:
            with urllib.request.urlopen(url, timeout=60) as source, open(tmp, "wb") as target:
                shutil.copyfileobj(source, target)
            if sha_file(tmp) != sha256:
                raise SystemExit(f"{url} did not give the expected file (SHA-256 {sha256}); try again")
    except OSError as error:                              # no connection, no such file, disk full
        raise SystemExit(f"{url} could not be downloaded ({error}). On a machine without internet access, put the file "
                         f"at {path}") from None
    return path


def checkout(url, commit, folder):
    """The files of a git repository at one commit."""
    folder.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(folder)]
    subprocess.run([*git, "init", "--quiet"], check=True)
    if subprocess.run([*git, "checkout", "--quiet", commit], capture_output=True).returncode:       # not here yet
        subprocess.run([*git, "fetch", "--quiet", "--depth", "1", url, commit], check=True)
        subprocess.run([*git, "checkout", "--quiet", commit], check=True)


def model(repo, download=False):
    """The local folder of a pinned model in the Hugging Face cache."""
    from huggingface_hub import snapshot_download
    revision, files, _ = MODELS[repo]
    try:
        folder = Path(snapshot_download(repo, revision=revision, allow_patterns=files, local_files_only=not download))
    except FileNotFoundError:                             # huggingface_hub's LocalEntryNotFoundError
        raise SystemExit(f"{repo} is not in the Hugging Face cache; run step=prepare with the same preset") from None
    # an interrupted download leaves a folder with files missing
    needed = {f for f in files if "*" not in f}
    for index in folder.glob("*.index.json"):
        needed |= set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    missing = sorted(f for f in needed if any(fnmatch(f, pattern) for pattern in files) and not (folder / f).is_file())
    if missing:
        raise SystemExit(f"the download of {repo} is not complete ({', '.join(missing[:3])}); run step=prepare again "
                         "with the same preset")
    return str(folder)


def provide(folder, metrics, prepare):
    """Make sure that everything the metrics load is there.  Without step=prepare (``prepare``), only the FILES are
    downloaded, 4 to 245 MB each; the models and the source of VQAScore must be there."""
    folder = Path(folder)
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
        if set(metrics) & set(used_by.split()):
            model(repo, prepare)


def import_module_only(name, root=None):
    """Import ``package.sub.module`` without running the ``__init__`` files of its parent packages, which in some
    evaluation packages import training code and every other model."""
    parts = name.split(".")
    root = root or next(p for p in sys.path if Path(p, parts[0]).is_dir())
    for depth in range(1, len(parts)):
        parent = ".".join(parts[:depth])
        if parent not in sys.modules:
            sys.modules[parent] = types.ModuleType(parent)
            sys.modules[parent].__path__ = [str(Path(root, *parts[:depth]))]
    return importlib.import_module(name)
