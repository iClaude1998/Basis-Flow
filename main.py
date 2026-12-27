"""Start or resume the distillation of a student.

    python main.py task=sana_4step                      # 4-NFE student; task=sana_1step for 1 NFE
    python main.py task=sana_4step mode=preview         # print the schedule
    python main.py task=sana_4step mode=check           # is every file in place?
    python main.py task=sana_4step corpus.mode=online   # teacher targets computed during training

The configuration (``configs/``; any value can be set on the command line) is frozen into <run_dir>/config.yaml, and one
``train.py`` per GPU is started with it.  The same command resumes from the latest checkpoint.  SIGUSR1 or SIGTERM, or a
file <run_dir>/STOP, makes the trainer write a checkpoint after the current update and stop; the exit code is then 75.
"""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from utils.config import REPO, freeze, missing_assets, recipe_sha256, validate
from utils.io import write_text
from utils.schedule import Schedule


def freeze_into(run_dir, cfg):
    """Write the configuration of the run; a run folder keeps the recipe it was started with."""
    path = run_dir / "config.yaml"
    if path.is_file() and recipe_sha256(OmegaConf.load(path)) != recipe_sha256(cfg):
        raise SystemExit(f"{run_dir} holds a run with another recipe; choose another run_name")
    write_text(path, OmegaConf.to_yaml(cfg))
    return path


def train(cfg, config):
    """Run the training processes with the frozen configuration and wait for them."""
    stop = config.with_name("STOP")
    stop.unlink(missing_ok=True)
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.touch())
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={cfg.batch.world_size}", REPO / "train.py", "--config", config]
    defaults = {"OMP_NUM_THREADS": "4", "TORCHINDUCTOR_CACHE_DIR": f"{cfg.paths.run_root}/inductor_cache"}
    # not subprocess.run, which on Ctrl-C would kill torchrun before it has stopped the ranks
    if subprocess.Popen(command, env={**defaults, **os.environ}).wait():
        raise SystemExit("the training failed; see the output above")


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg):
    if cfg.mode == "preview":
        print(json.dumps(Schedule.from_config(cfg).preview(), indent=2))
        return
    cfg = freeze(cfg)
    validate(cfg)
    missing = missing_assets(cfg)
    if missing:
        raise SystemExit("missing files:\n  " + "\n  ".join(missing))
    if cfg.mode == "check":
        print(f"every file is in place; the run folder is {cfg.paths.run_dir}")
        return
    run_dir = Path(cfg.paths.run_dir)
    config = freeze_into(run_dir, cfg)
    final = f"checkpoints/checkpoint-s{cfg.schedule.total_updates:06d}-d*/manifest.json"
    if not any(run_dir.glob(final)):
        train(cfg, config)
    if not any(run_dir.glob(final)):
        print("stopped before the last update; run the same command to go on", flush=True)
        sys.exit(75)
    print(f"the training is complete: {next(run_dir.glob(final)).parent}")


if __name__ == "__main__":
    main()
