"""The images of the benchmark: prompts with their noise seeds, and the photographs of COCO."""
import hashlib
import os
from pathlib import Path

from utils.config import REPO
from utils.prompts import normalize_prompt

FOLDER = REPO / "assets" / "benchmark"
PROMPTS = {                  # the prompts, the identifier of image i, and the text whose hash is its noise seed
    "heldout": ("laion_heldout_5k.txt", "laion65_{:05d}", "MFD_PAPER_PROTOCOL_EVAL_V1|heldout_noise|{}|{}"),
    "coco": ("coco2014_30k.txt", "coco30k_{:06d}", "COCO2014_ZERO_SHOT_EVAL_V1|coco14_30k|noise|{}|{}")}


def read_prompts(dataset):
    """One prompt per line, exactly as written; the newline after the last one may be missing."""
    text = (FOLDER / PROMPTS[dataset][0]).read_text(encoding="utf-8")
    return text.removesuffix("\n").split("\n")


def prompt_records(dataset, limit=None):
    """The images of a dataset: identifier, prompt, noise seed, file.  The seed is a hash of the image's number and
    prompt, so every model draws image i from the same noise.  These are the seeds of the paper's BasisFlow row."""
    _, uid_format, seed_format = PROMPTS[dataset]
    records = []
    for i, prompt in enumerate(read_prompts(dataset)[:limit]):
        uid = uid_format.format(i)
        text = normalize_prompt(prompt) if dataset == "heldout" else prompt
        digest = hashlib.sha256(seed_format.format(i, text).encode()).digest()
        records.append({"uid": uid, "prompt": prompt, "seed": int.from_bytes(digest[:8], "little") % (2 ** 63 - 1),
                        "file": f"images/{i // 1000:03d}/{uid}.png"})
    return records


def photograph_ids(limit=None):
    """The numbers of the 40,504 photographs of COCO val2014."""
    return (FOLDER / "coco2014_val_ids.txt").read_text().split()[:limit]


def photograph_records(folder, limit=None):
    """The photographs of COCO val2014.  COCO 2017 ships the same files, split differently."""
    files = {}                                            # COCO_val2014_000000000042.jpg, or 000000000042.jpg
    for part in ("train2017", "val2017", "val2014"):
        if Path(folder, part).is_dir():
            files.update({name[-16:]: str(Path(folder, part, name)) for name in os.listdir(Path(folder, part))})
    records = [{"uid": i, "file": files.get(f"{int(i):012d}.jpg")} for i in photograph_ids(limit)]
    for r in records:
        if r["file"] is None:
            raise SystemExit(f"COCO photograph {r['uid']} is not in {folder}; paths.coco_images must hold val2014/, or "
                             "train2017/ and val2017/")
    return records
