"""What the training processes, one per GPU, tell each other."""
import torch
import torch.distributed as dist


def log(message):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(message, flush=True)


def any_rank(flag, device):
    """True on every rank if ``flag`` is true on one of them, so that all take the same branch."""
    flag = torch.tensor(int(flag), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag)


def mean_over_ranks(values, device):
    """{name: number} -> the means over all ranks"""
    means = torch.tensor([float(v) for v in values.values()], device=device, dtype=torch.float64)
    dist.all_reduce(means)
    return dict(zip(values, (means / dist.get_world_size()).tolist()))


def gather(value):
    """[the value of rank 0, the value of rank 1, ...] on every rank"""
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, value)
    return parts


def average_gradients(parameters):
    for p in parameters:
        dist.all_reduce(p.grad)
        p.grad /= dist.get_world_size()
