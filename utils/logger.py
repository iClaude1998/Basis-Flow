"""What a training run records: ``logs/trace.jsonl`` with one row per optimizer update, and Weights & Biases."""
import os
import uuid

import torch.distributed as dist
from omegaconf import OmegaConf

from utils.distributed import mean_over_ranks
from utils.io import append_jsonl


def start_wandb(cfg, run_dir):
    """W&B reads its WANDB_* variables itself.  A resumed run goes on in the same W&B run, except offline, where W&B
    cannot continue a run and every start gets a run of its own."""
    import wandb
    path = run_dir / "wandb_run_id.txt"
    if not path.is_file():
        path.write_text(uuid.uuid4().hex[:8])
    online = os.environ.get("WANDB_MODE", "online") == "online"
    return wandb.init(id=path.read_text().strip() if online else None, resume="allow" if online else None, dir=run_dir,
                      config=OmegaConf.to_container(cfg), project=os.environ.get("WANDB_PROJECT", "basisflow"),
                      name=os.environ.get("WANDB_NAME", cfg.run_name))


class RunLog:
    def __init__(self, cfg, run_dir, device):
        self.path, self.device = run_dir / "logs/trace.jsonl", device
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.wandb = start_wandb(cfg, run_dir) if cfg.train.wandb and dist.get_rank() == 0 else None

    def update(self, role, n, k, values):
        """After an update of the ``student`` or the ``discriminator``: write the means of the values over the ranks."""
        values = mean_over_ranks(values, self.device)
        if dist.get_rank() == 0:
            append_jsonl(self.path, {"role": role, "student_updates": n, "discriminator_updates": k, **values})
            self.metrics({f"{role}/{name}": value for name, value in values.items()}, n + k)
        return values

    def metrics(self, values, step):
        if self.wandb:
            self.wandb.log(values, step=step)
