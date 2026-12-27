"""A small benchmark with stand-ins for everything that needs a GPU, a model or a download.

The datasets have a dozen prompts, the images are 8 x 8 pixels, and a "feature" is a random vector that depends on the
image only.  All bookkeeping is the real one: options, image sets, result files, distances, tables.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from hydra import compose, initialize_config_dir
from PIL import Image

import benchmark
from metrics import assets, clip, common, distances, identity, inception, reference
from utils.config import freeze
from utils.io import sha_file

IMAGES, SHARD, DIMENSION = 12, 5, 16
SCORES = {"scores": ("aesthetic", "pick_score", "hps_v2", "image_reward", "clip_score"), "lpips": ("lpips_t",),
          "vqascore": ("vqascore",), "unifiedreward": ("unified_reward",), "terravis": ("terravis",)}


def config(*options):
    with initialize_config_dir(str(Path(benchmark.__file__).parent / "configs"), version_base=None):
        return compose("benchmark", ["paths.asset_root=/assets", "paths.run_root=/runs", *options])


def numbers(path, size):
    """Random numbers that depend on the contents of a file only."""
    seed = int.from_bytes(hashlib.sha256(Path(path).read_bytes()).digest()[:8], "little")
    return np.random.default_rng(seed).normal(size=size).astype(np.float32)


class Benchmark(benchmark.Benchmark):
    weights_sha256, broken, interrupt_after = "c" * 64, (), None

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.started, self.generated = [], 0

    def python(self, environment):
        return sys.executable

    def checkpoint(self):
        return Path("/student.safetensors"), self.weights_sha256, "b" * 64

    def run(self, module, *arguments, gpus=None):
        """What ``python -m metrics.<module>`` does, in this process and without its model."""
        arguments = [str(a) for a in arguments]
        self.started.append("speed" if "--speed" in arguments else module)
        sets = list(itertools.takewhile(lambda a: not a.startswith("--"), arguments))
        if module in self.broken:
            self.failed.append(module)
            return False
        if "--speed" in arguments:
            path = Path(arguments[arguments.index("--speed") + 1])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"ms_per_image": 460.0, "gpu": "none", "images": 32}))
        elif module == "generate":
            for images in map(common.ImageSet, sets):
                for r in images.records:
                    if images.path(r).is_file():
                        continue
                    if self.generated == self.interrupt_after:
                        return False
                    images.path(r).parent.mkdir(parents=True, exist_ok=True)
                    pixels = numbers(images.folder / "source.json", (IMAGES, 8, 8, 3))[int(r["uid"][-2:])] * 40 + 128
                    Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(images.path(r))
                    self.generated += 1
        else:
            pair = module == "lpips"
            with mock.patch.object(sys, "argv", [module, *arguments]):
                if module == "distances":
                    distances.main()
                else:
                    common.run(module, "", lambda args: lambda images, records: self.results(module, images, records),
                               *([("--teacher", {})] if pair else []),
                               reference=lambda args: common.ImageSet(args.teacher).key if pair else None)
        return True

    def results(self, module, images, records):
        if module in ("inception", "clip"):
            return np.stack([numbers(images.path(r), DIMENSION) for r in records])
        return [dict(zip(SCORES[module], map(float, numbers(images.path(r), 5)))) for r in records]


class Case(unittest.TestCase):
    """Every test starts with an empty folder ``self.root`` for assets and results."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        data = self.root / "repository" / "assets" / "benchmark"
        data.mkdir(parents=True)
        for dataset, (file, *_) in benchmark.PROMPTS.items():
            (data / file).write_text("".join(f"{dataset} prompt {i}\n" for i in range(IMAGES)))
        (data / "coco2014_val_ids.txt").write_text("".join(f"{i}\n" for i in range(IMAGES)))
        photographs = self.root / "assets" / "coco" / "val2014"
        photographs.mkdir(parents=True)
        for i in range(IMAGES):
            Image.new("RGB", (8, 9), (i, 2 * i, 3 * i)).save(photographs / f"COCO_val2014_{i:012d}.jpg")
        (self.root / "assets" / "model").mkdir()
        (self.root / "assets" / "model" / "model_index.json").write_text("{}")
        (self.root / "assets" / "pca_basis.npz").write_text("")
        check = assets.check_environment                          # only the environment of the tests exists
        for patch in (mock.patch.object(assets, "check_environment",
                                        lambda name, *others: check(name, *others) if name == "main" else None),
                      mock.patch.object(benchmark, "REPO", self.root / "repository"),
                      mock.patch.object(reference, "BENCHMARK", data),
                      mock.patch.object(reference, "DIMENSION", DIMENSION),
                      mock.patch.object(common, "SHARD", SHARD),
                      mock.patch.dict(inception.SETTINGS, dimension=DIMENSION),
                      mock.patch.dict(clip.SETTINGS, dimension=DIMENSION),
                      mock.patch.object(distances, "torch_device", lambda: "cpu"),
                      mock.patch.object(identity, "base_model", lambda folder: {"transformer": "a" * 64}),
                      mock.patch.object(assets, "provide"), mock.patch("torch.cuda.device_count", lambda: 8),
                      mock.patch("sys.stdout")):
            patch.start()
            self.addCleanup(patch.stop)

    def benchmark(self, *options, **attributes):
        """``python benchmark.py <options>``.  -> the finished benchmark"""
        cfg = config("name=student", f"paths.asset_root={self.root / 'assets'}", f"paths.run_root={self.root / 'runs'}",
                     f"paths.model={self.root / 'assets' / 'model'}", *options)
        run = Benchmark(freeze(cfg), benchmark.plan(cfg))
        for name, value in attributes.items():
            setattr(run, name, value)
        run.start()
        return run

    def fails(self, text, *options, **attributes):
        """The command stops with an error message that contains ``text``."""
        with self.assertRaises(SystemExit) as stopped:
            self.benchmark(*options, **attributes)
        self.assertIn(text, str(stopped.exception))

    def results(self, preset, folder="student"):
        return json.loads((self.root / "runs" / "benchmark" / folder / f"results_{preset}.json").read_text())

    def cells(self, preset, folder="student"):
        """{(dataset, value): (value, status)} of the student's results."""
        found = {}
        for dataset, x in self.results(preset, folder)["datasets"].items():
            for name, cell in {**x["distances"], **x["scores"].get("student", {})}.items():
                found[dataset, name] = cell["value"], cell["status"]
        return found

    def snapshot(self):
        """{file: SHA-256} of everything below the results folder."""
        return {p: sha_file(p) for p in (self.root / "runs").rglob("*") if p.is_file()}

    def publish(self, dataset):
        """Make the teacher's images of the dataset, and publish their statistics as a GitHub release would."""
        run = self.benchmark("preset=fid_t", f"datasets={dataset}", "teacher_reference=generate", "name=publisher")
        teacher = common.ImageSet(run.teacher / dataset)
        folder = reference.BENCHMARK / reference.FOLDERS[dataset]
        folder.mkdir()
        file = folder / "release.npz"
        reference.save(file, *reference.gaussian(teacher.features("inception")))
        prompts = identity.manifest(teacher.records)
        described = {k: v for k, v in teacher.source.items() if k != "prompts_sha256"}
        (folder / "metadata.json").write_text(json.dumps({
            "dataset": {"samples": IMAGES}, "manifest": {"sha256": hashlib.sha256(prompts.encode()).hexdigest()},
            "teacher": {"identity": described}, "inception": {"identity": common.identity("inception")},
            "statistics": {"url": file.as_uri(), "sha256": sha_file(file)}}))
        return file
