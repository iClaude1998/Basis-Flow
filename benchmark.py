"""BasisFlow benchmark — the paper's evaluation of a distilled SANA student.

    python benchmark.py preset=smoke task=sana_4step inference.checkpoint=<checkpoint>                 # does it run?
    python benchmark.py preset=fid_t task=sana_4step inference.checkpoint=<checkpoint> datasets=heldout
    python benchmark.py preset=table1 task=sana_4step inference.checkpoint=<checkpoint> step=prepare   # downloads
    python benchmark.py preset=table1 task=sana_4step inference.checkpoint=<checkpoint> 'gpus=[0,1]'

Student and teacher draw the same images: the LAION-Aesthetic held-out 5K and COCO 2014 30K prompts, each from its
own start noise.  A preset says what is measured, and with it which environments, models and images are needed:

  smoke      FID-T of 8 images per dataset, a functional test                                     this environment
  fid_t      FID-T of Table 1, against published statistics of the teacher's images               this environment
  table1     FID-T, KID-T, CMMD-T, LPIPS-T, FID to the COCO photographs, time per image           + metrics
  table5     Aesthetic, PickScore, HPSv2, ImageReward, UnifiedReward, CLIPScore, VQAScore,        + metrics, judges
             TerraVis, of student and teacher
  all        both tables (default)

The other options narrow a preset down; none of them adds to it:

  step               one step instead of all of them: images, speed, round1 (distances to the teacher), round2 (image
                     scores), tables.  step=prepare checks the environments and downloads what the preset needs
  datasets           heldout, coco or both
  skip               metrics to leave out; the tables then say "skipped", also if a result of an earlier run exists
  limit              only the first N images of every dataset, kept apart in smoke<N>/ and marked as a functional test
  teacher_reference  fid_t only: precomputed, or generate to make the teacher's images as the other presets do

Finished work is never recomputed: after an interruption, start the same command again.  metrics/identity.py says when
stored work counts as the same.  This file only starts the ``metrics`` modules, on every GPU of ``gpus``.

Results: ``<paths.benchmark>/<name>/fid_t.md``, ``table1.md``, ``table5.md`` and ``results_<preset>.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import hydra
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from metrics import assets, distances, identity, reference, tables
from metrics.common import ImageSet
from metrics.common import identity as metric_identity
from metrics.generate import SPEED
from utils.config import freeze, register_resolvers, validate
from utils.io import atomic_write_text, sha_file
from utils.prompts import normalize_prompt

register_resolvers()


class Metric(NamedTuple):
    environment: str         # main: this interpreter; metrics, judges: metrics/requirements
    step: str
    values: tuple            # what it adds to the tables


METRICS = {                  # module of metrics/
    "inception": Metric("main", "round1", ("fid_t", "fid", "kid_t")),
    "clip": Metric("metrics", "round1", ("cmmd_t",)),
    "lpips": Metric("metrics", "round1", ("lpips_t",)),
    "scores": Metric("metrics", "round2", ("aesthetic", "pick_score", "hps_v2", "image_reward", "clip_score")),
    "vqascore": Metric("metrics", "round2", ("vqascore",)),
    "unifiedreward": Metric("judges", "round2", ("unified_reward",)),
    "terravis": Metric("judges", "round2", ("terravis",))}
PRESETS = {                  # (steps, metrics)
    "smoke": (("images", "round1", "tables"), ("inception",)),
    "fid_t": (("images", "round1", "tables"), ("inception",)),
    "table1": (("images", "speed", "round1", "tables"), ("inception", "clip", "lpips")),
    "table5": (("images", "round2", "tables"), ("scores", "vqascore", "unifiedreward", "terravis")),
    "all": (("images", "speed", "round1", "round2", "tables"), tuple(METRICS))}
FID_T_ONLY = ("smoke", "fid_t")
SMOKE_IMAGES = 8
PROMPTS = {                  # the prompts, the identifier of image i, and the text whose hash is its noise seed
    "heldout": ("laion_heldout_5k.txt", "laion65_{:05d}", "MFD_PAPER_PROTOCOL_EVAL_V1|heldout_noise|{}|{}"),
    "coco": ("coco2014_30k.txt", "coco30k_{:06d}", "COCO2014_ZERO_SHOT_EVAL_V1|coco14_30k|noise|{}|{}")}


# ---------------------------------------------------------------------- what the command line asks for
class Plan(NamedTuple):
    preset: str
    steps: tuple             # in order, or ("prepare",)
    metrics: tuple           # of the preset, without the skipped ones
    skipped: tuple
    datasets: tuple
    limit: int | None        # images per dataset of a functional test
    reference: str           # FID-T compares with "precomputed" statistics, or the teacher "generate"s its images
    gpus: tuple


def stop(message):
    raise SystemExit(f"benchmark: {message}")


def as_list(value):
    """``gpus=0`` on the command line means ``gpus=[0]``."""
    return list(value) if OmegaConf.is_list(value) else [value]


def plan(cfg) -> Plan:
    """Check the options of configs/benchmark.yaml before anything is loaded, downloaded or written."""
    preset, step, limit = str(cfg.preset), str(cfg.step), cfg.limit
    skip, datasets, gpus = as_list(cfg.skip), as_list(cfg.datasets), as_list(cfg.gpus)
    if preset not in PRESETS:
        stop(f"preset={preset} does not exist; there are {', '.join(PRESETS)}")
    steps, metrics = PRESETS[preset]
    if step in ("prepare", *steps):
        steps = (step,)
    elif step != "all":
        stop(f"step={step} is not part of preset={preset}, which has {', '.join(steps)}, and prepare")

    if not set(skip) <= set(METRICS):
        stop(f"skip={skip}: the metrics are {', '.join(METRICS)}")
    skipped, metrics = tuple(m for m in metrics if m in skip), tuple(m for m in metrics if m not in skip)
    if not metrics:
        stop(f"skip={skip} leaves nothing to measure of preset={preset}")
    if not datasets or len(set(datasets)) < len(datasets) or not set(datasets) <= set(PROMPTS):
        stop(f"datasets={datasets}: give {', '.join(PROMPTS)} or both, each once")
    if not gpus or len(set(gpus)) < len(gpus) or not all(type(g) is int and g >= 0 for g in gpus):
        stop(f"gpus={gpus}: give at least one GPU number, each once, e.g. 'gpus=[0,1]'")

    if limit is None and preset == "smoke":
        limit = SMOKE_IMAGES
    if limit is not None:
        size = min(len(read_prompts(d)) for d in datasets)
        if type(limit) is not int or limit < 2:
            stop(f"limit={limit}: a functional test needs 2 images or more, because one image has no covariance; "
                 "limit=null evaluates every image")
        if limit >= size:
            stop(f"limit={limit} covers a whole dataset ({size} images); leave it out for the full evaluation")
    wanted = cfg.teacher_reference
    if wanted not in (None, "precomputed", "generate"):
        stop(f"teacher_reference={wanted}: give precomputed or generate")
    if wanted == "precomputed" and preset not in FID_T_ONLY:
        stop(f"teacher_reference=precomputed works with preset=fid_t only: preset={preset} compares image by image, or "
             "scores the teacher's images, and needs teacher_reference=generate")
    if wanted == "precomputed" and limit is not None:
        stop(f"teacher_reference=precomputed describes all images of a dataset and cannot be compared with {limit}; "
             "a functional test needs teacher_reference=generate")
    precomputed = preset == "fid_t" and limit is None and wanted != "generate"
    return Plan(preset, steps, metrics, skipped, tuple(datasets), limit, "precomputed" if precomputed else "generate",
                tuple(gpus))


# ---------------------------------------------------------------------- what is evaluated
def read_prompts(dataset):
    """One prompt per line, exactly as written; the newline after the last one may be missing."""
    text = (REPO / "assets" / "benchmark" / PROMPTS[dataset][0]).read_text(encoding="utf-8")
    return text.removesuffix("\n").split("\n")


def prompt_records(dataset, limit):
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


def photograph_ids(limit):
    """The numbers of the 40,504 photographs of COCO val2014."""
    return (REPO / "assets" / "benchmark" / "coco2014_val_ids.txt").read_text().split()[:limit]


def photograph_records(folder, limit):
    """The photographs of COCO val2014.  COCO 2017 ships the same files, split differently."""
    places = [(Path(folder) / "val2014", "COCO_val2014_{:012d}.jpg"), (Path(folder) / "train2017", "{:012d}.jpg"),
              (Path(folder) / "val2017", "{:012d}.jpg")]
    places = [(place, name, set(os.listdir(place))) for place, name in places if place.is_dir()]
    records = []
    for i in map(int, photograph_ids(limit)):
        found = [place / name.format(i) for place, name, files in places if name.format(i) in files]
        if not found:
            raise SystemExit(f"COCO photograph {i} is not in {folder}; paths.coco_images must hold val2014/, or "
                             "train2017/ and val2017/")
        records.append({"uid": str(i), "file": str(found[0])})
    return records


def image_set(folder, records, source):
    """Describe an image set on disk, or make sure that the existing one is this one.  Nothing is ever overwritten."""
    lines, file = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), folder / "images.jsonl"
    if not (folder / "source.json").is_file() and not file.is_file():
        atomic_write_text(folder / "source.json", json.dumps(source, indent=2, sort_keys=True) + "\n")
    try:
        found = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        stop(f"{folder / 'source.json'} cannot be read ({error}); choose another name=... or paths.benchmark=...")
    different = identity.differences(found, source)
    if file.is_file() and not different and file.read_text(encoding="utf-8") != lines:
        different = ["images.jsonl does not hold these prompts and seeds"]
    if different:
        stop(f"{folder} holds images made from something else, or by another version of this code:\n  "
             + "\n  ".join(different) + "\nThey are left as they are. Choose another name=... for another student, or "
             "another paths.benchmark=... for other teacher settings")
    if not file.is_file():
        atomic_write_text(file, lines)


# ---------------------------------------------------------------------- the benchmark
class Benchmark:
    def __init__(self, cfg, plan):
        self.cfg, self.plan, self.failed, self.status = cfg, plan, [], {}
        root = Path(cfg.paths.benchmark) / (f"smoke{plan.limit}" if plan.limit else "")
        self.student, self.teacher = root / cfg.name, root / f"teacher_{cfg.backbone.name}"
        self.real = root / "real_coco"
        self.assets = Path(cfg.paths.benchmark_assets)
        self.photographs = ("coco" in plan.datasets and "inception" in plan.metrics and plan.preset not in FID_T_ONLY
                            and bool({"round1", "tables", "prepare"} & set(plan.steps)))
        self.compared_with = {}  # (dataset, "teacher" or "real"): key of what the student's images are compared with

    # ---- processes
    def python(self, environment):
        """The interpreter of an environment."""
        python = sys.executable if environment == "main" else self.cfg.python[environment]
        if python is None:
            stop(f"preset={self.plan.preset} needs the environment of {assets.REQUIREMENTS[environment]}: pass its "
                 f"interpreter as python.{environment}=..., or export BASISFLOW_{environment.upper()}_PYTHON")
        return str(python)

    def run(self, module, *arguments, gpus=None):
        """``python -m metrics.<module> ...`` on every GPU at once, each process with its share.  -> success"""
        python = self.python(METRICS[module].environment if module in METRICS else "main")
        visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
        gpus = [visible[g] if visible else str(g) for g in gpus or self.plan.gpus]
        environment = {"VLLM_CACHE_ROOT": str(self.assets / "cache" / "vllm"),
                       "TORCHINDUCTOR_CACHE_DIR": str(self.assets / "cache" / "inductor"),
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

    def start(self):
        self.check()
        self.provide()
        if self.plan.steps == ("prepare",):
            return print(f"[benchmark] preset={self.plan.preset} is prepared", flush=True)
        self.describe()
        for step in self.plan.steps:
            getattr(self, step)()
        if self.failed:
            raise SystemExit(f"failed: {', '.join(self.failed)} (see above); start the same command again to retry")

    # ---- before anything expensive
    def metrics_to_run(self):
        return [m for m in self.plan.metrics if METRICS[m].step in self.plan.steps or self.plan.steps == ("prepare",)]

    def check(self):
        """Fail now, not after hours of downloads or a day of image generation.  Downloads nothing."""
        cfg, steps, metrics = self.cfg, set(self.plan.steps), self.metrics_to_run()
        for name in dict.fromkeys(METRICS[m].environment for m in metrics):
            assets.check_environment(name, self.python(name), [m for m in metrics if METRICS[m].environment == name])
        if not (Path(cfg.paths.model) / "model_index.json").is_file():
            stop(f"the base model is not at {cfg.paths.model} (paths.model); README, \"Quick Start\", has the download "
                 "command")
        if not Path(cfg.paths.basis).is_file():
            stop(f"the temporal basis is not at {cfg.paths.basis} (paths.basis); it comes with the released weights")
        if self.photographs and {"round1", "prepare"} & steps and self.photographs_unread():
            photograph_records(cfg.paths.coco_images, self.plan.limit)
        if {"images", "speed", "round1", "round2"} & steps:
            import torch
            if max(self.plan.gpus) >= torch.cuda.device_count():
                stop(f"gpus={list(self.plan.gpus)}, but {torch.cuda.device_count()} GPUs are visible here "
                     f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')})")
        if "prepare" not in steps:
            self.weights = self.checkpoint()

    def provide(self):
        """Download what is missing; step=prepare also gets the large models."""
        metrics = self.metrics_to_run()
        assets.provide(self.assets, metrics, self.plan.steps == ("prepare",))
        if self.plan.reference == "precomputed" and metrics:
            for dataset in self.plan.datasets:
                reference.provide(dataset, self.assets)

    def photographs_unread(self):
        return not (self.real / "source.json").is_file() or bool(ImageSet(self.real).unfinished("inception"))

    def checkpoint(self):
        """(path, SHA-256 of its contents, SHA-256 of its basis) of the student, checked against the configuration."""
        from utils.checkpoint import latest_checkpoint, load_inference_state
        cfg = self.cfg
        path = cfg.inference.checkpoint or latest_checkpoint(cfg.paths.run_dir)
        if path is None or not Path(path).exists():
            stop(f"no checkpoint at {path or cfg.paths.run_dir}; pass inference.checkpoint=<file or folder>")
        path = Path(path).absolute()
        print(f"[benchmark] checking {path}", flush=True)
        try:
            state = load_inference_state(path)
            nfe, trained_with = int(state["curriculum"]["nfe"]), state["input_hashes"]["basis"]
        except Exception as error:                        # whatever torch or safetensors make of another file
            stop(f"{path} is not a BasisFlow checkpoint ({type(error).__name__}: {error})")
        sha256 = sha_file(path / "state.pt" if path.is_dir() else path)
        if path.is_dir() and json.loads((path / "manifest.json").read_text())["files"]["state.pt"] != sha256:
            stop(f"{path / 'state.pt'} is damaged: its SHA-256 is not the one in manifest.json")
        if nfe != int(cfg.schedule.nfe):
            stop(f"{path} is a {nfe}-NFE student and this task has {cfg.schedule.nfe}; use task=sana_{nfe}step")
        basis = sha_file(cfg.paths.basis)
        if basis != trained_with:
            stop(f"{cfg.paths.basis} is not the temporal basis this student was trained with")
        return path, sha256, basis

    def describe(self):
        """Write or check the descriptions of all image sets, and the configuration the workers read."""
        cfg, plan = self.cfg, self.plan
        checkpoint, sha256, basis = self.weights
        cfg.inference.checkpoint = str(checkpoint)
        print(f"[benchmark] checking {cfg.paths.model}", flush=True)
        settings, model = OmegaConf.to_container(cfg), identity.base_model(cfg.paths.model)
        student = identity.student_images(settings, model, sha256, basis)
        teacher = identity.teacher_images(settings, model)
        for dataset in plan.datasets:
            records = prompt_records(dataset, plan.limit)
            prompts = {"prompts_sha256": hashlib.sha256(identity.manifest(records).encode()).hexdigest()}
            if plan.reference == "precomputed":
                reference.check(dataset, records, teacher)
                self.compared_with[dataset, "teacher"] = reference.metadata(dataset)["statistics"]["sha256"]
            else:
                image_set(self.teacher / dataset, records, {**teacher, **prompts})
                self.compared_with[dataset, "teacher"] = ImageSet(self.teacher / dataset).key
            image_set(self.student / dataset, records, {**student, **prompts})
        if self.photographs:
            ids = photograph_ids(plan.limit)
            source = {"photographs": "COCO val2014", "images": len(ids),
                      "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
            if "round1" in plan.steps and self.photographs_unread():        # the folder may have moved since
                records = photograph_records(cfg.paths.coco_images, plan.limit)
                atomic_write_text(self.real / "source.json", json.dumps(source, indent=2) + "\n")
                atomic_write_text(self.real / "images.jsonl", "".join(json.dumps(r) + "\n" for r in records))
            self.compared_with["coco", "real"] = identity.key(source)
        atomic_write_text(self.student / "config.yaml", OmegaConf.to_yaml(cfg))

    # ---- steps
    def sets(self, *folders):
        return [folder / dataset for dataset in self.plan.datasets for folder in folders]

    def both(self):
        """The student's image sets, and the teacher's unless statistics replace them."""
        return self.sets(self.student, *([] if self.plan.reference == "precomputed" else [self.teacher]))

    def unread(self, folder):
        """Are images of a set missing that a metric still has to read?  step=images makes them all."""
        if ImageSet(folder).complete():
            return False
        student = ImageSet(self.student / folder.name)
        return self.plan.steps == ("images",) or any(
            student.unfinished("lpips", self.compared_with[folder.name, "teacher"]) if m == "lpips"
            else ImageSet(folder).unfinished(m) for m in self.plan.metrics)

    def images(self):
        for kind, folder in (("teacher", self.teacher), ("student", self.student)):
            todo = [s for s in self.both() if s.parent == folder and self.unread(s)]
            if todo and not self.run("generate", *todo, "--config", self.student / "config.yaml", "--model", kind):
                raise SystemExit(f"the {kind}'s images are not complete (see above); start the same command again to "
                                 "continue")

    def speed_file(self):
        return self.sets(self.student)[0] / "metrics" / "speed" / f"{identity.key(SPEED)}.json"

    def speed(self):
        self.status["speed"] = "cached"
        if not self.speed_file().is_file():
            ok = self.run("generate", self.sets(self.student)[0], "--config", self.student / "config.yaml", "--speed",
                          self.speed_file(), gpus=self.plan.gpus[:1])
            self.status["speed"] = "computed" if ok else "failed"

    def metric(self, module, image_sets, *arguments, compared_with=None):
        """One metric on image sets; nothing is started if all its results exist."""
        if module not in self.plan.metrics:
            return
        finished = [s for s in image_sets if not ImageSet(s).unfinished(module, compared_with)]
        if len(finished) < len(image_sets):
            self.run(module, *image_sets, "--assets", self.assets, *arguments)
        for s in image_sets:
            self.status[s, module] = ("cached" if s in finished else
                                      "failed" if ImageSet(s).unfinished(module, compared_with) else "computed")

    def distance_file(self, dataset, distance):
        compared_with = self.compared_with[dataset, "real" if distance == "fid" else "teacher"]
        return distances.result_file(ImageSet(self.student / dataset), distance, compared_with)

    def compared(self, dataset, distance):
        """The image sets whose features a distance reads."""
        published = distance == "fid_t" and self.plan.reference == "precomputed"
        return [self.student / dataset] + ([self.real] if distance == "fid" else [] if published else
                                           [self.teacher / dataset])

    def reported(self, dataset, step):
        """The values of a step that the tables of this preset show for a dataset: {value: metric it comes from}."""
        return {v: m for m in (*self.plan.metrics, *self.plan.skipped) if METRICS[m].step == step
                for v in METRICS[m].values
                if (v == "fid_t" or self.plan.preset not in FID_T_ONLY) and (v != "fid" or dataset == "coco")}

    def distances(self, dataset):
        wanted = [v for v, m in self.reported(dataset, "round1").items() if v != "lpips_t" and m in self.plan.metrics]
        todo = [v for v in wanted if not self.distance_file(dataset, v).is_file()]
        ready = [v for v in todo if not any(ImageSet(s).unfinished(distances.DEFINITIONS[v][0])
                                            for s in self.compared(dataset, v))]
        if ready:
            against = (["--published", dataset, "--assets", self.assets] if self.plan.reference == "precomputed" else
                       ["--teacher", self.teacher / dataset]) + (["--real", self.real] if "fid" in ready else [])
            self.run("distances", self.student / dataset, "--distances", *ready, *against, gpus=self.plan.gpus[:1])
        for v in wanted:
            self.status[dataset, v] = ("cached" if v not in todo else
                                       "computed" if self.distance_file(dataset, v).is_file() else "failed")

    def round1(self):
        self.metric("inception", self.both() + ([self.real] if self.photographs else []))
        self.metric("clip", self.both())
        for dataset in self.plan.datasets:
            self.metric("lpips", [self.student / dataset], "--teacher", self.teacher / dataset,
                        compared_with=self.compared_with[dataset, "teacher"])
            self.distances(dataset)

    def round2(self):
        self.metric("scores", self.both())
        self.metric("vqascore", self.both())
        server = ["--logs", self.student / "logs", "--memory-fraction", self.cfg.judge_memory_fraction,
                  "--start-timeout", self.cfg.judge_start_timeout]
        self.metric("unifiedreward", self.both(), *server)
        self.metric("terravis", self.both(), *server)

    # ---- results
    def result(self, value, status):
        """One cell of the tables: a value, and where it comes from (metrics/tables.py)."""
        if status is None:
            status = "missing" if value is None else "cached"
        return {"value": None if status in ("skipped", "failed") else value, "status": status}

    def tables(self):
        plan, results = self.plan, {}
        for dataset in plan.datasets:
            student = ImageSet(self.student / dataset)
            measured = results[dataset] = {"images": len(student.records), "distances": {}, "scores": {}}
            for v, m in self.reported(dataset, "round1").items():
                if m in plan.skipped:
                    value, status = None, "skipped"
                elif v == "lpips_t":
                    value = tables.mean_score(student, m, v, self.compared_with[dataset, "teacher"])[0]
                    status = self.status.get((student.folder, m))
                else:
                    value, status = tables.distance(self.distance_file(dataset, v), v), self.status.get((dataset, v))
                measured["distances"][v] = self.result(value, status)
            for who, folder in (("teacher", self.teacher), ("student", self.student)):
                for v, m in self.reported(dataset, "round2").items():
                    skipped = m in plan.skipped
                    value, unscored = (None, 0) if skipped else tables.mean_score(ImageSet(folder / dataset), m, v)
                    status = "skipped" if skipped else self.status.get((folder / dataset, m))
                    cell = measured["scores"].setdefault(who, {})[v] = self.result(value, status)
                    if unscored:
                        cell["images_without_score"] = unscored
        speed = None
        if "speed" in PRESETS[plan.preset][0]:
            found = json.loads(self.speed_file().read_text()) if self.speed_file().is_file() else {}
            speed = {**found, **self.result(found.get("ms_per_image"), self.status.get("speed"))}
        for text in tables.write(self.student, {
                "preset": plan.preset, "functional_test": plan.limit is not None, "name": str(self.cfg.name),
                "nfe": int(self.cfg.schedule.nfe), "teacher_reference": plan.reference, "speed": speed,
                "datasets": results,
                "student": {d: ImageSet(self.student / d).source for d in plan.datasets},
                "made_on": {str(s.relative_to(self.student.parent)): tables.made_on(s) for s in self.both()},
                "compared_with": {" ".join(k): v for k, v in self.compared_with.items()},
                "metrics": {m: metric_identity(m) for m in plan.metrics},
                "config": OmegaConf.to_container(self.cfg)}):
            print("\n" + text, flush=True)


@hydra.main(version_base=None, config_path="configs", config_name="benchmark")
def main(cfg: DictConfig) -> None:
    asked = plan(cfg)
    cfg = freeze(cfg)
    validate(cfg)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    Benchmark(cfg, asked).start()


if __name__ == "__main__":
    main()
