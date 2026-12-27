"""What all metrics share: image sets with their results, and the command line of a metric.

Every metric runs as ``python -m metrics.<name> <image set> ...``; ``benchmark.py`` starts them.  Most need other
package versions than the training code and run in environments of their own (``metrics/requirements``), so this file
imports the standard library, NumPy and Pillow only.

An image set is a folder:

    images.jsonl                          one line per image: uid, file, and for generated images prompt and seed
    source.json                           what the images were made from (metrics/identity.py)
    made_on.jsonl                         the GPUs and library versions that made them
    images/000/<uid>.png                  the images (``file`` may also be an absolute path: real photographs)
    metrics/<metric>/<key>/00000.json     results, one file per SHARD images (.npy for features)

A result file is written when its shard is finished and never computed again, so a metric can be stopped and started
again, and several processes can share an image set.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from metrics import identity
from utils.io import atomic, write_json, write_text

SHARD = 400                  # images per result file; a multiple of every metric's batch size


class ImageSet:
    def __init__(self, folder):
        self.folder = Path(folder)
        with open(self.folder / "images.jsonl", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f]
        self.source = json.loads((self.folder / "source.json").read_text(encoding="utf-8"))
        self.key = identity.key(self.source)

    def path(self, record):
        return self.folder / record["file"]              # an absolute ``file`` replaces the folder

    def image(self, record):
        from PIL import Image
        try:
            with Image.open(self.path(record)) as image:
                return image.convert("RGB")
        except (OSError, SyntaxError) as error:           # PIL reports some broken files as SyntaxError
            raise SystemExit(f"{self.path(record)} is missing or damaged ({error}). Delete a damaged generated image "
                             "and start the same command again: it is made anew") from None

    def complete(self):
        return all(self.path(r).is_file() for r in self.records)

    @property
    def made_on(self):
        """The GPUs and library versions that made the images."""
        path = self.folder / "made_on.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        return [json.loads(line) for line in dict.fromkeys(lines)]

    # ---- results of a metric.  ``reference``: key of the image set it compares with, if there is one
    @property
    def shards(self):
        return range(-(-len(self.records) // SHARD))

    def shard(self, index):
        return self.records[index * SHARD:(index + 1) * SHARD]

    def results(self, metric, reference=None):
        return self.folder / "metrics" / metric / identity.key(identity.metric(metric, reference))

    def result_file(self, metric, index, reference=None):
        suffix = ".npy" if metric in ("inception", "clip") else ".json"
        return self.results(metric, reference) / f"{index:05d}{suffix}"

    def unfinished(self, metric, reference=None):
        return [i for i in self.shards if not self.result_file(metric, i, reference).is_file()]

    def save(self, metric, index, results, reference=None):
        """``results``: an array [n, d] of features, or one dictionary of scores per image."""
        for record, x in zip(self.shard(index), results, strict=True):
            numbers = x if isinstance(x, np.ndarray) else [v for v in x.values() if isinstance(v, float)]
            if not np.isfinite(numbers).all():
                raise SystemExit(f"{metric} of {self.path(record)} is not a finite number; nothing was saved")
        path = self.result_file(metric, index, reference)
        write_json(path.with_name("identity.json"), identity.metric(metric, reference))
        if isinstance(results, np.ndarray):
            with atomic(path) as tmp:
                np.save(tmp, results)
        else:
            write_json(path, {r["uid"]: x for r, x in zip(self.shard(index), results)})

    def features(self, metric):
        """All features [n, d] of the set; stops at a missing or damaged file."""
        shards, dimension = [], identity.metric(metric)["settings"]["dimension"]
        for i in self.shards:
            path, shape = self.result_file(metric, i), (len(self.shard(i)), dimension)
            try:
                x = np.load(path, allow_pickle=False)
            except (OSError, ValueError, EOFError) as error:
                raise damaged(path, error) from None
            if x.shape != shape:
                raise damaged(path, f"it holds {x.shape} numbers instead of {shape}")
            if not np.isfinite(x).all():
                raise damaged(path, "it holds NaN or infinite values")
            shards.append(x)
        return np.concatenate(shards)

    def scores(self, metric, reference=None):
        """The scores of all images, in the order of the set; None while shards are missing."""
        if self.unfinished(metric, reference):
            return None
        found = []
        for i in self.shards:
            path = self.result_file(metric, i, reference)
            try:
                scores = json.loads(path.read_text(encoding="utf-8"))
                found += [scores[r["uid"]] for r in self.shard(i)]
            except (OSError, ValueError, KeyError) as error:
                raise damaged(path, error) from None
        return found


def damaged(path, error):
    return SystemExit(f"{path} is missing or damaged ({error}). Delete it and start the same command again: only this "
                      "file is computed anew")


def write_image_set(folder, records, source):
    write_text(folder / "images.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    write_json(folder / "source.json", source)


def image_set(folder, records, source):
    """The image set of these records, started if ``folder`` does not exist.  Stops if it holds something else."""
    if not folder.exists():
        write_image_set(folder, records, source)
    try:
        images = ImageSet(folder)
    except (OSError, ValueError) as error:
        raise SystemExit(f"{folder} is not an image set of this version ({error}). It is left as it is; choose another "
                         "name=... or paths.benchmark=...") from None
    different = identity.differences(images.source, source)
    if not different and images.records != records:
        different = ["images.jsonl does not hold these prompts and seeds"]
    if different:
        raise SystemExit(f"{folder} holds images made from something else, or by another version of this code:\n  "
                         + "\n  ".join(different) + "\nThey are left as they are. Choose another name=... for another "
                         "student, or another paths.benchmark=... for other teacher settings")
    return images


def check_paired(student, teacher):
    """Stop unless both sets hold the same images in the same order: identifier, prompt and noise seed."""
    if len(student.records) != len(teacher.records):
        raise SystemExit(f"{student.folder} holds {len(student.records)} images and {teacher.folder} "
                         f"{len(teacher.records)}; they cannot be compared")
    for i, (a, b) in enumerate(zip(student.records, teacher.records)):
        for field in ("uid", "prompt", "seed"):
            if a[field] != b[field]:
                raise SystemExit(f"{student.folder} and {teacher.folder} are not paired: image {i} has {field} "
                                 f"{a[field]!r} in the first and {b[field]!r} in the second")


# ---------------------------------------------------------------------- a metric as a program
def run(metric, description, load_model, *arguments):
    """The command line of a metric.  ``load_model(args)`` returns a function (image set, records of one shard) ->
    results; it is called only if a shard is unfinished."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", help="image set folders")
    p.add_argument("--assets", help="folder of `benchmark.py step=prepare`")
    p.add_argument("--num-workers", type=int, default=1, help="split the shards over this many processes ...")
    p.add_argument("--worker", type=int, default=0, help="... this one takes index %% num_workers == worker")
    p.add_argument("--teacher", help="the teacher's image set, for a metric that compares pairs of images")
    for name, options in arguments:
        p.add_argument(name, **options)
    args = p.parse_args()
    if args.assets:
        os.environ["TORCH_HOME"] = args.assets            # Inception and AlexNet weights
    score, reference = None, ImageSet(args.teacher).key if args.teacher else None
    for images in map(ImageSet, args.images):
        for i in images.unfinished(metric, reference):
            if i % args.num_workers == args.worker:
                score = score or load_model(args)
                images.save(metric, i, score(images, images.shard(i)), reference)
                done = min((i + 1) * SHARD, len(images.records))
                print(f"[{metric}] {images.folder}: {done}/{len(images.records)}", flush=True)


def batches(records, load, size):
    """(records, what ``load`` makes of them) batch by batch, in order; threads load ahead."""
    with ThreadPoolExecutor(8) as pool:
        loaded = pool.map(load, records)
        for start in range(0, len(records), size):
            batch = records[start:start + size]
            yield batch, [next(loaded) for _ in batch]


def torch_device():
    """The one GPU the driver made visible, with the reduced-precision TF32 kernels off."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    return torch.device("cuda:0")
