"""BasisFlow benchmark — the paper's evaluation of a distilled SANA student.

    python benchmark.py step=prepare                                          # downloads, once
    python benchmark.py task=sana_4step inference.checkpoint=<checkpoint>     # everything else
    python benchmark.py task=sana_4step inference.checkpoint=<checkpoint> 'gpus=[0,1]' step=round1
    python benchmark.py task=sana_4step inference.checkpoint=<checkpoint> limit=8       # smoke test

Student and teacher draw the same images: the LAION-Aesthetic held-out 5K and COCO 2014 30K prompts, each
from its own start noise.  Two rounds of metrics compare them:

  round 1 (Table 1)   how close the student is to the teacher: FID-T, KID-T, CMMD-T and LPIPS-T, plus FID to the
                      real COCO photographs and the time per image
  round 2 (Table 5)   what the images score, student and teacher: Aesthetic, PickScore, HPSv2, ImageReward,
                      UnifiedReward, CLIPScore, VQAScore, TerraVis

Steps
  prepare    download the metric models (about 110 GB) and check the two metric environments
  images     the images of the teacher (shared by all students) and of the student
  speed      milliseconds per image at batch size 1
  round1, round2, tables

The metrics need other package versions than training and run in two environments of their own (README,
"Evaluation").  This file only starts the ``metrics`` modules one after another, on every GPU of ``gpus``.
Finished work is never recomputed: after an interruption, start the same command again.

Results: ``<paths.benchmark>/<name>/table1.md``, ``table5.md`` and ``results.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from metrics import assets, tables
from metrics.common import ImageSet
from utils.config import freeze, register_resolvers, validate
from utils.io import atomic_write_text, sha_file
from utils.prompts import normalize_prompt

register_resolvers()
STEPS = ("images", "speed", "round1", "round2", "tables")
METRICS = {                  # module of metrics/: (its environment, the step that runs it)
    "inception": ("metrics", "round1"), "clip": ("metrics", "round1"), "lpips": ("metrics", "round1"),
    "scores": ("metrics", "round2"), "vqascore": ("metrics", "round2"), "unifiedreward": ("judges", "round2"),
    "terravis": ("judges", "round2")}
PROMPTS = {                  # the prompts, the identifier of image i, and the text whose hash is its noise seed
    "heldout": ("laion_heldout_5k.txt", "laion65_{:05d}", "MFD_PAPER_PROTOCOL_EVAL_V1|heldout_noise|{}|{}"),
    "coco": ("coco2014_30k.txt", "coco30k_{:06d}", "COCO2014_ZERO_SHOT_EVAL_V1|coco14_30k|noise|{}|{}")}


# ---------------------------------------------------------------------- what is evaluated
def prompt_records(dataset, limit):
    """The images of a dataset: identifier, prompt, noise seed, file.  The seed is a hash of the image's number and
    prompt, so every model draws image i from the same noise.  These are the seeds of the paper's BasisFlow row."""
    file, uid_format, seed_format = PROMPTS[dataset]
    prompts = (REPO / "assets" / "benchmark" / file).read_text(encoding="utf-8").split("\n")[:-1]
    records = []
    for i, prompt in enumerate(prompts[:limit]):
        uid = uid_format.format(i)
        text = normalize_prompt(prompt) if dataset == "heldout" else prompt
        digest = hashlib.sha256(seed_format.format(i, text).encode()).digest()
        records.append({"uid": uid, "prompt": prompt, "seed": int.from_bytes(digest[:8], "little") % (2 ** 63 - 1),
                        "file": f"images/{i // 1000:03d}/{uid}.png"})
    return records


def photograph_records(folder, limit):
    """The 40,504 photographs of COCO val2014.  COCO 2017 ships the same files, split differently."""
    ids = (REPO / "assets" / "benchmark" / "coco2014_val_ids.txt").read_text().split()[:limit]
    places = [(Path(folder) / "val2014", "COCO_val2014_{:012d}.jpg"), (Path(folder) / "train2017", "{:012d}.jpg"),
              (Path(folder) / "val2017", "{:012d}.jpg")]
    places = [(place, name, set(os.listdir(place))) for place, name in places if place.is_dir()]
    records = []
    for i in map(int, ids):
        found = [place / name.format(i) for place, name, files in places if name.format(i) in files]
        if not found:
            raise SystemExit(f"COCO photograph {i} is not in {folder}; paths.coco_images must hold val2014/, or "
                             "train2017/ and val2017/")
        records.append({"uid": str(i), "file": str(found[0])})
    return records


def image_set(folder, records, source):
    """Describe an image set on disk, or make sure that the existing one is this one."""
    contents = {"images.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                "source.json": json.dumps(source, indent=2, sort_keys=True) + "\n"}
    for name, text in contents.items():
        if not (folder / name).is_file():
            atomic_write_text(folder / name, text)
        elif (folder / name).read_text(encoding="utf-8") != text:
            raise SystemExit(f"{folder} holds the images of another model or other settings ({name} differs); choose "
                             "another name=..., or another paths.benchmark=... for other teacher settings")


# ---------------------------------------------------------------------- the benchmark
def as_list(value):
    """``gpus=0`` on the command line means ``gpus=[0]``."""
    return list(value) if OmegaConf.is_list(value) else [value]


class Benchmark:
    def __init__(self, cfg):
        self.cfg, self.failed = cfg, []
        self.skip, self.datasets, gpus = set(as_list(cfg.skip)), as_list(cfg.datasets), as_list(cfg.gpus)
        self.limit = int(cfg.limit) if cfg.limit else None
        root = Path(cfg.paths.benchmark) / (f"smoke{self.limit}" if self.limit else "")
        self.student, self.teacher = root / cfg.name, root / f"teacher_{cfg.backbone.name}"
        self.real = root / "real_coco"
        if not self.skip <= set(METRICS) or not self.datasets or not set(self.datasets) <= set(PROMPTS):
            raise SystemExit(f"skip takes {', '.join(METRICS)}; datasets takes {', '.join(PROMPTS)}")
        visible = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
        if visible and max(gpus) >= len(visible):
            raise SystemExit(f"gpus={gpus} counts within CUDA_VISIBLE_DEVICES={','.join(visible)}")
        self.gpus = [visible[g] if visible else str(g) for g in gpus]

    # ---- processes
    def run(self, python, module, *arguments, gpus=None):
        """``python -m metrics.<module> ...`` on every GPU at once, each process with its share.  -> success"""
        gpus = gpus or self.gpus
        cache = Path(self.cfg.paths.benchmark_assets, "cache")
        environment = {"VLLM_CACHE_ROOT": str(cache / "vllm"), "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
                       **os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
        workers = []
        try:
            for i, gpu in enumerate(gpus):
                environment["CUDA_VISIBLE_DEVICES"] = gpu
                share = ["--num-workers", str(len(gpus)), "--worker", str(i)] if len(gpus) > 1 else []
                workers.append(subprocess.Popen([python, "-m", f"metrics.{module}", *map(str, arguments), *share],
                                                cwd=REPO, env=environment))
            ok = not any([w.wait() for w in workers])
        finally:                                          # Ctrl-C or `kill`: take the workers along
            for w in workers:
                w.terminate()
            for w in workers:
                w.wait()
        if not ok:
            self.failed += [module] if module not in self.failed else []
            print(f"[benchmark] metrics.{module} FAILED", flush=True)
        return ok

    def python(self, environment):
        python = self.cfg.python[environment]
        if python is None:
            raise SystemExit(f"python.{environment} is not set: pass the interpreter of the environment built from "
                             f"metrics/requirements/{environment}.txt, or export "
                             f"BASISFLOW_{environment.upper()}_PYTHON")
        return str(python)

    def metric(self, module, image_sets, *arguments):
        """One metric on image sets; nothing is started if all its results exist."""
        if module not in self.skip and any(ImageSet(s).unfinished(module) for s in image_sets):
            self.run(self.python(METRICS[module][0]), module, *image_sets, "--assets",
                     self.cfg.paths.benchmark_assets, *arguments)

    # ---- steps
    def prepare(self):
        wanted = set(METRICS) - self.skip
        assets.provide(self.cfg.paths.benchmark_assets, wanted, download=True)
        packages = {"metrics": ("torch", "transformers", "pytorch_fid", "lpips", "open_clip", "ImageReward", "timm",
                                "fairscale", "cv2"), "judges": ("vllm", "openai", "terravis")}
        for environment in sorted({METRICS[m][0] for m in wanted}):
            check = ("import sys, importlib.util as u; missing = [p for p in sys.argv[1:] if not u.find_spec(p)]; "
                     "sys.exit(f'not installed: {missing}' if missing else 0)")
            if subprocess.run([self.python(environment), "-c", check, *packages[environment]]).returncode:
                raise SystemExit(f"the {environment} environment is incomplete ({self.python(environment)})")
        if "coco" in self.datasets:
            photograph_records(self.cfg.paths.coco_images, None)
        print("[prepare] complete", flush=True)

    def check(self, steps):
        """Fail now, not after a day of image generation, if a metric could not run."""
        wanted = {m for m, (_, step) in METRICS.items() if step in steps} - self.skip
        for environment in {METRICS[m][0] for m in wanted}:
            self.python(environment)
        assets.provide(self.cfg.paths.benchmark_assets, wanted, download=False)

    def describe(self):
        """Write or check the descriptions of all image sets, and the configuration the workers read."""
        from utils.checkpoint import latest_checkpoint
        cfg = self.cfg
        checkpoint = cfg.inference.checkpoint or latest_checkpoint(cfg.paths.run_dir)
        checkpoint = Path(checkpoint) if checkpoint else None
        if checkpoint is None or not checkpoint.exists():
            raise SystemExit(f"no checkpoint at {checkpoint or cfg.paths.run_dir}; pass inference.checkpoint=...")
        cfg.inference.checkpoint = str(checkpoint.absolute())
        sha = (json.loads((checkpoint / "manifest.json").read_text())["files"]["state.pt"] if checkpoint.is_dir()
               else sha_file(checkpoint))
        batches = OmegaConf.to_container(cfg.images)
        student = {"checkpoint_sha256": sha, "weights": str(cfg.inference.weights), "nfe": int(cfg.schedule.nfe),
                   "batch": batches["student_batch"], "decode_batch": batches["decode_batch"]}
        teacher = {"model": Path(cfg.paths.model).name, "sampler": OmegaConf.to_container(cfg.backbone.teacher),
                   "batch": batches["teacher_batch"], "decode_batch": batches["decode_batch"]}
        for dataset in self.datasets:
            records = prompt_records(dataset, self.limit)
            image_set(self.student / dataset, records, student)
            image_set(self.teacher / dataset, records, teacher)
        if "coco" in self.datasets and not (self.real / "images.jsonl").is_file():
            image_set(self.real, photograph_records(cfg.paths.coco_images, self.limit), {"photographs": "COCO val2014"})
        atomic_write_text(self.student / "config.yaml", OmegaConf.to_yaml(cfg))

    def sets(self, *folders):
        return [folder / dataset for dataset in self.datasets for folder in folders]

    def images(self):
        for kind, folder in (("teacher", self.teacher), ("student", self.student)):
            todo = [s for s in self.sets(folder) if not ImageSet(s).complete()]
            if todo and not self.run(sys.executable, "generate", *todo, "--config", self.student / "config.yaml",
                                     "--model", kind):
                raise SystemExit("the images are not complete; start the same command again to continue")

    def speed(self):
        if not (self.student / "speed.json").is_file():
            self.run(sys.executable, "generate", self.sets(self.student)[0], "--config", self.student / "config.yaml",
                     "--speed", self.student / "speed.json", gpus=self.gpus[:1])

    def round1(self):
        both = self.sets(self.student, self.teacher)
        self.metric("inception", both + ([self.real] if "coco" in self.datasets else []))
        self.metric("clip", both)
        for dataset in self.datasets:
            student, teacher = self.student / dataset, self.teacher / dataset
            self.metric("lpips", [student], "--teacher", teacher)
            if not {"inception", "clip"} <= self.skip:
                real = ["--real", self.real] if dataset == "coco" else []
                self.run(self.python("metrics"), "distances", student, "--teacher", teacher, *real, gpus=self.gpus[:1])

    def round2(self):
        both = self.sets(self.student, self.teacher)
        self.metric("scores", both)
        self.metric("vqascore", both)
        server = ["--logs", self.student / "logs", "--memory-fraction", self.cfg.judge_memory_fraction]
        self.metric("unifiedreward", both, *server)
        self.metric("terravis", both, *server)

    def tables(self):
        for text in tables.write(self.student, self.teacher, self.datasets, f"{self.cfg.name} (this run)",
                                 int(self.cfg.schedule.nfe), self.limit):
            print("\n" + text, flush=True)


@hydra.main(version_base=None, config_path="configs", config_name="benchmark")
def main(cfg: DictConfig) -> None:
    cfg = freeze(cfg)
    validate(cfg)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    benchmark = Benchmark(cfg)
    if cfg.step == "prepare":
        return benchmark.prepare()
    steps = STEPS if cfg.step == "all" else (cfg.step,)
    if not set(steps) <= set(STEPS):
        raise SystemExit(f"step must be one of: prepare, {', '.join(STEPS)}, all")
    benchmark.check(steps)
    benchmark.describe()
    for step in steps:
        getattr(benchmark, step)()
    if benchmark.failed:
        raise SystemExit(f"failed: {', '.join(benchmark.failed)} (see above); start the same command again to retry")


if __name__ == "__main__":
    main()
