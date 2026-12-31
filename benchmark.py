"""The paper's evaluation of a distilled SANA student.

    python benchmark.py preset=smoke task=sana_4step inference.checkpoint=<checkpoint>                 # does it run?
    python benchmark.py preset=fid_t task=sana_4step inference.checkpoint=<checkpoint> datasets=heldout
    python benchmark.py preset=table1 task=sana_4step inference.checkpoint=<checkpoint> step=prepare   # downloads
    python benchmark.py preset=table1 task=sana_4step inference.checkpoint=<checkpoint> 'gpus=[0,1]'

Student and teacher draw the same images: the LAION-Aesthetic held-out 5K and COCO 2014 30K prompts, each from its own
start noise.  A preset says what is measured, and with it which environments, models and images are needed:

    smoke     FID-T of 8 images per dataset, a functional test                                      this environment
    fid_t     FID-T of Table 1, against published statistics of the teacher's images                this environment
    table1    FID-T, KID-T, CMMD-T, LPIPS-T, FID to the COCO photographs, time per image            + metrics
    table5    Aesthetic, PickScore, HPSv2, ImageReward, UnifiedReward, CLIPScore, VQAScore,         + metrics, judges
              TerraVis, of student and teacher
    all       both tables (default)

The other options, described in configs/benchmark.yaml, narrow a preset down; none of them adds to it.

Finished work is never computed again: after an interruption, start the same command once more.  metrics/identity.py
says when stored work counts as the same.  This file only starts the ``metrics`` modules, on every GPU of ``gpus``.

Results: ``<paths.benchmark>/<name>/fid_t.md``, ``table1.md``, ``table5.md`` and ``results_<preset>.json``.
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import hydra
import torch
from omegaconf import OmegaConf

from metrics import assets, distances, identity, reference, tables
from metrics.common import ImageSet, image_set, write_image_set
from metrics.datasets import PROMPTS, photograph_ids, photograph_records, prompt_records, read_prompts
from utils.checkpoint import latest_checkpoint, load_inference_state, verify
from utils.config import REPO, freeze
from utils.io import sha_file, write_text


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
METRIC_OF = {value: name for name, metric in METRICS.items() for value in metric.values}
TABLE1 = ("speed", *tables.DISTANCES)
TABLE5 = tuple(value for metrics in tables.SCORES.values() for value in metrics)
PRESETS = {                  # (steps, values)
    "smoke": (("images", "round1", "tables"), ("fid_t",)),
    "fid_t": (("images", "round1", "tables"), ("fid_t",)),
    "table1": (("images", "speed", "round1", "tables"), TABLE1),
    "table5": (("images", "round2", "tables"), TABLE5),
    "all": (("images", "speed", "round1", "round2", "tables"), TABLE1 + TABLE5)}
SMOKE_IMAGES = 8


# ---------------------------------------------------------------------- what the command line asks for
class Plan(NamedTuple):
    preset: str
    prepare: bool            # only check and download
    steps: tuple
    values: tuple            # of the preset
    metrics: tuple           # that give them, without the skipped ones
    skipped: tuple
    datasets: tuple
    limit: int | None        # images per dataset of a functional test
    precomputed: bool        # FID-T compares with the published statistics, and the teacher makes no images
    gpus: tuple


def require(condition, message):
    if not condition:
        raise SystemExit(f"benchmark: {message}")


def make_plan(cfg):
    """Check the options of configs/benchmark.yaml before anything is loaded, downloaded or written."""
    preset, step, limit, wanted = cfg.preset, cfg.step, cfg.limit, cfg.teacher_reference
    skip, datasets, gpus = (tuple(x) if OmegaConf.is_list(x) else (x,) for x in (cfg.skip, cfg.datasets, cfg.gpus))
    require(preset in PRESETS, f"preset={preset} does not exist; there are {', '.join(PRESETS)}")
    steps, values = PRESETS[preset]
    require(step in ("all", "prepare", *steps),
            f"step={step} is not part of preset={preset}, which has {', '.join(steps)}, and prepare")
    require(set(skip) <= set(METRICS), f"skip={list(skip)}: the metrics are {', '.join(METRICS)}")
    used = [m for m in METRICS if set(METRICS[m].values) & set(values)]
    metrics, skipped = tuple(m for m in used if m not in skip), tuple(m for m in used if m in skip)
    require(metrics, f"skip={list(skip)} leaves nothing to measure of preset={preset}")
    require(datasets and len(set(datasets)) == len(datasets) and set(datasets) <= set(PROMPTS),
            f"datasets={list(datasets)}: give {', '.join(PROMPTS)} or both, each once")
    require(gpus and len(set(gpus)) == len(gpus) and all(type(g) is int and g >= 0 for g in gpus),
            f"gpus={list(gpus)}: give at least one GPU number, each once, e.g. 'gpus=[0,1]'")
    if preset == "smoke" and limit is None:
        limit = SMOKE_IMAGES
    if limit is not None:
        size = min(len(read_prompts(d)) for d in datasets)
        require(type(limit) is int and limit >= 2, f"limit={limit}: a functional test needs 2 images or more, because "
                "one image has no covariance; limit=null evaluates every image")
        require(limit < size, f"limit={limit} covers a whole dataset ({size} images); leave it out for the full "
                "evaluation")
    require(wanted in (None, "precomputed", "generate"), f"teacher_reference={wanted}: give precomputed or generate")
    if wanted == "precomputed":
        require(preset in ("smoke", "fid_t"), f"teacher_reference=precomputed works with preset=fid_t only: "
                f"preset={preset} compares image by image, or scores the teacher's images, and needs "
                "teacher_reference=generate")
        require(limit is None, f"teacher_reference=precomputed describes all images of a dataset and cannot be "
                f"compared with {limit}; a functional test needs teacher_reference=generate")
    return Plan(preset, step == "prepare", steps if step in ("all", "prepare") else (step,), values, metrics, skipped,
                datasets, limit, preset == "fid_t" and limit is None and wanted != "generate", gpus)


# ---------------------------------------------------------------------- the benchmark
class Benchmark:
    def __init__(self, cfg, plan):
        self.cfg, self.plan, self.failed = cfg, plan, set()
        root = Path(cfg.paths.benchmark, f"smoke{plan.limit}" if plan.limit else "")
        self.student, self.teacher = root / cfg.name, root / f"teacher_{cfg.backbone.name}"
        self.photographs = root / "real_coco"
        self.assets = Path(cfg.paths.benchmark_assets)
        self.references = {}     # (dataset, "teacher" or "photographs"): key of what the student is compared with
        self.before = {}         # the results that were finished when this command started

    def start(self):
        plan = self.plan
        self.check()
        assets.provide(self.assets, self.metrics(), plan.prepare)
        if plan.precomputed and "round1" in plan.steps:
            for dataset in plan.datasets:
                reference.provide(dataset, self.assets)
        if plan.prepare:
            print(f"[benchmark] preset={plan.preset} is prepared", flush=True)
            return
        self.describe()
        self.before, steps = self.read(), plan.steps
        if "tables" in steps and all(cell in self.before or METRIC_OF.get(cell[-1]) in plan.skipped
                                     for cell in self.cells()):
            steps = ("tables",)                          # everything is measured, and the images may be gone by now
        for step in steps:
            getattr(self, step)()
        require(not self.failed, f"failed: {', '.join(sorted(self.failed))} (see above); start the same command again "
                "to retry")

    # ---- before anything expensive
    def metrics(self):
        """The metrics that the steps of this run compute."""
        return [m for m in self.plan.metrics if METRICS[m].step in self.plan.steps]

    def needs_photographs(self):
        return ("coco", "student", "fid") in self.cells() and "inception" in self.plan.metrics

    def photographs_read(self):
        """Their features are complete, so the photographs themselves are not needed any more."""
        return (self.photographs / "source.json").is_file() and not ImageSet(self.photographs).unfinished("inception")

    def check(self):
        """Fail now, not after hours of downloads or a day of image generation."""
        cfg, plan, metrics = self.cfg, self.plan, self.metrics()
        for name in dict.fromkeys(METRICS[m].environment for m in metrics):
            assets.check_environment(name, self.python(name), [m for m in metrics if METRICS[m].environment == name])
        require(Path(cfg.paths.model, "model_index.json").is_file(), f"the base model is not at {cfg.paths.model} "
                "(paths.model); README, \"Installation\", has the download command")
        require(Path(cfg.paths.basis).is_file(), f"the temporal basis is not at {cfg.paths.basis} (paths.basis); it "
                "comes with the released weights")
        if self.needs_photographs() and "round1" in plan.steps and not self.photographs_read():
            photograph_records(cfg.paths.coco_images, plan.limit)
        if not plan.prepare:
            require(plan.steps == ("tables",) or max(plan.gpus) < torch.cuda.device_count(),
                    f"gpus={list(plan.gpus)}, but {torch.cuda.device_count()} GPUs are visible here "
                    f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')})")
            self.weights = self.checkpoint()

    def checkpoint(self):
        """(SHA-256 of the student's weights, SHA-256 of its basis), checked against the configuration."""
        cfg = self.cfg
        path = cfg.inference.checkpoint or latest_checkpoint(cfg.paths.run_dir)
        require(path and Path(path).exists(), f"no checkpoint at {path or cfg.paths.run_dir}; pass "
                "inference.checkpoint=<file or folder>")
        path = Path(path).absolute()
        cfg.inference.checkpoint = str(path)
        print(f"[benchmark] checking {path}", flush=True)
        try:
            sha256 = sha_file(verify(path) if path.is_dir() else path)
            state = load_inference_state(path)
            nfe, trained_with = state["curriculum"]["nfe"], state["input_hashes"]["basis"]
        except Exception as error:                        # whatever torch or safetensors make of another file
            raise SystemExit(f"benchmark: {path} is not a BasisFlow checkpoint ({type(error).__name__}: "
                             f"{error})") from None
        require(nfe == cfg.schedule.nfe, f"{path} is a {nfe}-NFE student and this task has {cfg.schedule.nfe}; use "
                f"task=sana_{nfe}step")
        basis = sha_file(cfg.paths.basis)
        require(basis == trained_with, f"{cfg.paths.basis} is not the temporal basis this student was trained with")
        return sha256, basis

    def describe(self):
        """Write or check the descriptions of all image sets, and write the configuration that the workers read."""
        cfg, plan = self.cfg, self.plan
        print(f"[benchmark] checking {cfg.paths.model}", flush=True)
        settings, model = OmegaConf.to_container(cfg), identity.base_model(cfg.paths.model)
        student = identity.student_images(settings, model, *self.weights)
        teacher = identity.teacher_images(settings, model)
        for dataset in plan.datasets:
            records = prompt_records(dataset, plan.limit)
            prompts = {"prompts_sha256": hashlib.sha256(identity.manifest(records).encode()).hexdigest()}
            if plan.precomputed:
                reference.check(dataset, records, teacher)
                key = reference.metadata(dataset)["statistics"]["sha256"]
            else:
                key = image_set(self.teacher / dataset, records, {**teacher, **prompts}).key
            self.references[dataset, "teacher"] = key
            image_set(self.student / dataset, records, {**student, **prompts})
        if self.needs_photographs():
            ids = photograph_ids(plan.limit)
            source = {"photographs": "COCO val2014", "images": len(ids),
                      "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
            if "round1" in plan.steps and not self.photographs_read():      # their folder may have moved since
                write_image_set(self.photographs, photograph_records(cfg.paths.coco_images, plan.limit), source)
            self.references["coco", "photographs"] = identity.key(source)
        write_text(self.student / "config.yaml", OmegaConf.to_yaml(cfg))

    # ---- processes
    def python(self, environment):
        """The interpreter of an environment."""
        python = sys.executable if environment == "main" else self.cfg.python[environment]
        require(python, f"preset={self.plan.preset} needs the environment of {assets.REQUIREMENTS[environment]}: pass "
                f"its interpreter as python.{environment}=..., or export BASISFLOW_{environment.upper()}_PYTHON")
        return str(python)

    def run(self, module, *arguments, gpus=None):
        """``python -m metrics.<module> ...`` on every GPU at once, each process with its share.  -> success"""
        python = self.python(METRICS[module].environment if module in METRICS else "main")
        visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
        gpus = [visible[g] if visible else str(g) for g in gpus or self.plan.gpus]
        environment = {"VLLM_CACHE_ROOT": f"{self.assets}/cache/vllm",
                       "TORCHINDUCTOR_CACHE_DIR": f"{self.assets}/cache/inductor", **os.environ,
                       "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
        workers = []
        try:
            for i, gpu in enumerate(gpus):
                share = ["--num-workers", str(len(gpus)), "--worker", str(i)] if len(gpus) > 1 else []
                workers.append(subprocess.Popen([python, "-m", f"metrics.{module}", *map(str, arguments), *share],
                                                cwd=REPO, env={**environment, "CUDA_VISIBLE_DEVICES": gpu}))
            ok = not any([w.wait() for w in workers])
        finally:                                          # Ctrl-C or `kill`: take the workers along
            for w in workers:
                w.terminate()
            for w in workers:
                w.wait()
        if not ok:
            self.failed.add(module)
            print(f"[benchmark] metrics.{module} FAILED", flush=True)
        return ok

    # ---- steps
    def sets(self):
        """The image sets that a metric reads: the student's, and the teacher's unless statistics replace them."""
        folders = [self.student] if self.plan.precomputed else [self.student, self.teacher]
        return [folder / dataset for dataset in self.plan.datasets for folder in folders]

    def images(self):
        for kind, folder in (("teacher", self.teacher), ("student", self.student)):
            todo = [s for s in self.sets() if s.parent == folder and not ImageSet(s).complete()]
            require(not todo or self.run("generate", *todo, "--config", self.student / "config.yaml", "--model", kind),
                    f"the {kind}'s images are not complete (see above); start the same command again to continue")

    def speed(self):
        dataset = self.plan.datasets[0]
        if not self.result_file(dataset, "speed").is_file():
            self.run("generate", self.student / dataset, "--config", self.student / "config.yaml",
                     "--speed", self.result_file(dataset, "speed"), gpus=self.plan.gpus[:1])

    def metric(self, name, image_sets, *arguments, teacher=None):
        """One metric on image sets; nothing is started if all its results exist."""
        if name in self.plan.metrics and any(ImageSet(s).unfinished(name, teacher) for s in image_sets):
            self.run(name, *image_sets, "--assets", self.assets, *arguments)

    def round1(self):
        """The distances of Table 1."""
        self.metric("inception", self.sets() + ([self.photographs] if self.needs_photographs() else []))
        self.metric("clip", self.sets())
        for dataset in self.plan.datasets:
            self.metric("lpips", [self.student / dataset], "--teacher", self.teacher / dataset,
                        teacher=self.references[dataset, "teacher"])
        for dataset, _, value in self.cells():
            if (value in distances.DEFINITIONS and METRIC_OF[value] in self.plan.metrics
                    and METRIC_OF[value] not in self.failed and not self.result_file(dataset, value).is_file()):
                other = (["--images", self.photographs] if value == "fid" else
                         ["--published", dataset, "--assets", self.assets] if self.plan.precomputed else
                         ["--images", self.teacher / dataset])
                self.run("distances", self.student / dataset, value, *other, gpus=self.plan.gpus[:1])

    def round2(self):
        """The image scores of Table 5."""
        self.metric("scores", self.sets())
        self.metric("vqascore", self.sets())
        server = ["--logs", self.student / "logs", "--memory-fraction", self.cfg.judge_memory_fraction,
                  "--start-timeout", self.cfg.judge_start_timeout]
        self.metric("unifiedreward", self.sets(), *server)
        self.metric("terravis", self.sets(), *server)

    # ---- results
    def cells(self):
        """What the tables of the preset show: [(dataset, "student" or "teacher", value)]"""
        return [(dataset, who, value) for dataset in self.plan.datasets for value in self.plan.values
                for who in (("teacher", "student") if value in TABLE5 else ("student",))
                if (value != "fid" or dataset == "coco") and (value != "speed" or dataset == self.plan.datasets[0])]

    def result_file(self, dataset, value):
        """Of a value that has a file of its own: the speed and the distances."""
        if value == "speed":
            return self.student / dataset / "metrics" / "speed" / f"{identity.key(identity.SPEED)}.json"
        reference = self.references[dataset, "photographs" if value == "fid" else "teacher"]
        return distances.result_file(self.student / dataset, value, reference)

    def read(self):
        """The finished results: {cell: (number in the unit of the tables, number of images without a score)}"""
        found = {}
        for dataset, who, value in self.cells():
            metric, folder = METRIC_OF.get(value), self.teacher if who == "teacher" else self.student
            if metric in self.plan.skipped:
                continue
            if value == "speed" or value in distances.DEFINITIONS:
                path = self.result_file(dataset, value)
                if path.is_file():
                    found[dataset, who, value] = json.loads(path.read_text())["value"] * tables.SCALE.get(value, 1), 0
            else:
                teacher = self.references[dataset, "teacher"] if value == "lpips_t" else None
                scores = ImageSet(folder / dataset).scores(metric, teacher)
                if scores:
                    found[dataset, who, value] = tables.mean(scores, value)
        return found

    def tables(self):
        """Write the tables; metrics/tables.py says what the status of a value means."""
        plan, now, speed = self.plan, self.read(), None
        measured = {dataset: {"images": len(ImageSet(self.student / dataset).records), "distances": {}, "scores": {}}
                    for dataset in plan.datasets}
        for cell in self.cells():
            dataset, who, value = cell
            number, unscored = now.get(cell, (None, 0))
            status = ("skipped" if METRIC_OF.get(value) in plan.skipped else "cached" if cell in self.before else
                      "computed" if cell in now else "failed" if self.failed else "missing")
            result = {"value": number, "status": status, **({"images_without_score": unscored} if unscored else {})}
            if value == "speed":
                speed = {**(json.loads(self.result_file(dataset, value).read_text()) if cell in now else {}), **result}
            elif value in TABLE5:
                measured[dataset]["scores"].setdefault(who, {})[value] = result
            else:
                measured[dataset]["distances"][value] = result
        for text in tables.write(self.student, {
                "preset": plan.preset, "functional_test": plan.limit is not None, "name": str(self.cfg.name),
                "nfe": self.cfg.schedule.nfe, "speed": speed, "datasets": measured,
                "teacher_reference": "precomputed" if plan.precomputed else "generate",
                "student": {dataset: ImageSet(self.student / dataset).source for dataset in plan.datasets},
                "made_on": {f"{s.parent.name}/{s.name}": ImageSet(s).made_on for s in self.sets()},
                "compared_with": {" ".join(k): v for k, v in self.references.items()},
                "metrics": {m: identity.metric(m) for m in plan.metrics},
                "config": OmegaConf.to_container(self.cfg)}):
            print("\n" + text, flush=True)


@hydra.main(version_base=None, config_path="configs", config_name="benchmark")
def main(cfg):
    plan = make_plan(cfg)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    Benchmark(freeze(cfg), plan).start()


if __name__ == "__main__":
    main()
