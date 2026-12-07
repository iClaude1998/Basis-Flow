"""Thin torch.distributed helpers shared by the trainer, checkpoints and logging."""
from __future__ import annotations

import torch
import torch.distributed as dist


def distributed():
    return dist.is_available() and dist.is_initialized()


def barrier():
    if distributed():
        dist.barrier()


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if distributed() else (0, 1)


def collective_bad(bad, dev):
    """True on every rank if any rank reports a problem, so all ranks branch together."""
    flag = torch.tensor([int(bool(bad))], device=dev)
    if distributed():
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def log(msg):
    if rank_world()[0] == 0:
        print(msg, flush=True)
