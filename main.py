"""BasisFlow — select and start a distillation task.

    python main.py task=sana_4step                 # 4-NFE SANA student
    python main.py task=sana_1step                 # 1-NFE SANA student
    python main.py task=sana_4step mode=preview    # print the schedule only
    python main.py task=sana_4step mode=check      # verify that every asset is present
    python main.py task=sana_4step corpus.mode=online    # teacher targets computed during training

Configuration is composed by Hydra from ``configs/config.yaml`` (the method), ``configs/backbone/``
(the model) and ``configs/task/`` (the schedule; a task also picks its backbone); any value can be
overridden on the command line (``paths.asset_root=...``, ``train.wandb=false``, ...).

For ``mode=train`` this script freezes the resolved configuration into ``<run_dir>/config.yaml`` and
starts one ``train.py`` process per GPU.  Running the same command again resumes from the latest
checkpoint; a run directory is bound to one recipe and refuses a different one.

A SIGUSR1 / SIGTERM (for example from a scheduler before a time limit) asks the trainer to checkpoint
at the next update boundary and exit; resubmit the same command to continue.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.config import freeze, missing_assets, recipe_sha256, register_resolvers, validate
from utils.schedule import Schedule

register_resolvers()
STOP_TOKEN = "requested by main.py after a termination signal\n"


def bind_run_dir(cfg: DictConfig, run_dir: Path) -> Path:
    """Write the frozen configuration; refuse a run directory that belongs to another recipe."""
    run_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = run_dir / "config.yaml"
    if frozen_path.exists() and recipe_sha256(OmegaConf.load(frozen_path)) != recipe_sha256(cfg):
        raise SystemExit(f"{run_dir} already holds a run with a different recipe; choose a new run_dir")
    tmp = frozen_path.with_name("config.yaml.tmp")
    tmp.write_text(OmegaConf.to_yaml(cfg))
    os.replace(tmp, frozen_path)
    return frozen_path


def install_eval_sets(cfg: DictConfig, run_dir: Path):
    """Copy the shipped fixed evaluation sets into the run; never replace an existing file."""
    if cfg.paths.eval_sets is None:
        return                                      # the trainer derives them deterministically
    src, dst = Path(cfg.paths.eval_sets), run_dir / "data" / "eval_sets.pt"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if cfg.get("eval_sets_sha256") and digest != cfg.eval_sets_sha256:
        raise SystemExit("paths.eval_sets differs from eval_sets_sha256")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"refusing to replace the evaluation sets already frozen in {dst}")
    else:
        shutil.copy2(src, dst)


def launch(cfg: DictConfig, frozen_path: Path, run_dir: Path) -> int:
    world = int(cfg.batch.world_size)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
           "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "4"),
           "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "4"),
           "GLOO_SOCKET_IFNAME": "lo", "TMPDIR": str(run_dir / "tmp")}
    if bool(cfg.runtime.deterministic):
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"      # required before CUDA/cuBLAS initialisation
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(run_dir / "inductor_cache"))   # corpus.compile_teacher
    (run_dir / "tmp").mkdir(exist_ok=True)
    stop = run_dir / "STOP"
    if stop.exists() and stop.read_text() == STOP_TOKEN:
        stop.unlink()                                    # our own marker from an interrupted launch
    command = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={world}", str(REPO / "train.py"), "--config", str(frozen_path)]
    print("launching:", " ".join(command), flush=True)
    proc = subprocess.Popen(command, cwd=REPO, env=env)

    def request_checkpoint(signum, frame):
        if not stop.exists():                            # a STOP file placed by the user is left alone
            stop.write_text(STOP_TOKEN)
        print(f"signal {signum}: checkpoint requested; waiting for the trainer to exit", flush=True)

    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_checkpoint)
    return proc.wait()


def report(run_dir: Path, plan: Schedule) -> int:
    status_path = run_dir / "RUN_STATUS.json"
    if not status_path.exists():
        print("the trainer stopped before writing RUN_STATUS.json (checkpointed on request?); "
              "run the same command to resume", flush=True)
        return 75
    status = json.loads(status_path.read_text())
    if status["status"] != "COMPLETE":
        print(f"stopped at student update {status['student_step']}, discriminator update "
              f"{status['d_step']}; run the same command to resume", flush=True)
        return 75
    expected = (plan.total_updates, plan.expected_d(plan.total_updates))
    if (status["student_step"], status["d_step"]) != expected:
        raise SystemExit(f"completed counts {status['student_step']}/{status['d_step']} differ from {expected}")
    print(f"COMPLETE: {expected[0]} student + {expected[1]} discriminator = {sum(expected)} optimizer updates; "
          f"final checkpoint: {run_dir}/checkpoints/checkpoint-s{expected[0]:06d}-d{expected[1]:06d}", flush=True)
    return 0


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    plan = Schedule.from_config(cfg)
    if cfg.mode == "preview":
        print(json.dumps(plan.preview(), indent=2))
        return
    cfg = freeze(cfg)
    validate(cfg)
    missing = missing_assets(cfg)
    if cfg.mode == "check":
        print(json.dumps({"run_dir": cfg.paths.run_dir, "recipe_sha256": recipe_sha256(cfg),
                          "corpus_mode": str(cfg.corpus.mode), "missing": missing, "ready": not missing}, indent=2))
        sys.exit(0 if not missing else 2)
    if cfg.mode != "train":
        raise SystemExit("mode must be train, check or preview")
    if missing:
        raise SystemExit("required assets are missing:\n  " + "\n  ".join(missing))
    run_dir = Path(cfg.paths.run_dir)
    frozen_path = bind_run_dir(cfg, run_dir)
    install_eval_sets(cfg, run_dir)
    status_path = run_dir / "RUN_STATUS.json"
    if not (status_path.exists() and json.loads(status_path.read_text()).get("status") == "COMPLETE"):
        if status_path.exists():
            status_path.unlink()                         # a previous partial status; the trainer rewrites it
        code = launch(cfg, frozen_path, run_dir)
        if code:
            raise SystemExit(f"training exited with code {code}; see the output above")
    sys.exit(report(run_dir, plan))


if __name__ == "__main__":
    main()
