"""Finished work is reused only where it is valid, and nothing that exists is overwritten or deleted."""
import io
import json
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import benchmark
from metrics import common, datasets, inception, lpips
from standins import IMAGES, Case, config
from utils.checkpoint import FORMAT
from utils.config import freeze
from utils.io import sha_file

FID_T = ["preset=fid_t", "datasets=heldout", "teacher_reference=generate"]


class Resuming(Case):
    def test_the_second_run_computes_nothing(self):
        first = self.benchmark("preset=table1", "datasets=coco")
        self.assertEqual(first.started, ["generate", "generate", "speed", "inception", "clip", "lpips",
                                         "fid_t", "fid", "kid_t", "cmmd_t"])
        cells = self.cells("table1")
        self.assertEqual({name for _, name in cells}, {"fid_t", "fid", "kid_t", "cmmd_t", "lpips_t"})
        self.assertEqual({status for _, status in cells.values()}, {"computed"})
        before = self.snapshot()
        second = self.benchmark("preset=table1", "datasets=coco")
        self.assertEqual(second.started, [])
        self.assertEqual(self.cells("table1"), {k: (value, "cached") for k, (value, _) in cells.items()})
        changed = {p.name for p, sha256 in self.snapshot().items() if before.get(p) != sha256}
        self.assertEqual(changed, {"results_table1.json", "table1.md"})                  # they show the new states

    def test_an_interrupted_run_goes_on_where_it_stopped(self):
        whole = self.benchmark(*FID_T, "name=whole")
        self.fails("the student's images are not complete", *FID_T, interrupt_after=7)
        again = self.benchmark(*FID_T)
        self.assertEqual((whole.generated, again.generated), (2 * IMAGES, IMAGES - 7))
        self.assertEqual(self.cells("fid_t")["heldout", "fid_t"], self.cells("fid_t", "whole")["heldout", "fid_t"])

    def test_only_a_lost_file_is_computed_again(self):
        student = common.ImageSet(self.benchmark(*FID_T).student / "heldout")
        distance = next(student.folder.glob("metrics/fid_t/*.json"))
        lost, kept = (student.result_file("inception", i) for i in (1, 2))
        hashes, time = (sha_file(lost), sha_file(distance)), kept.stat().st_mtime_ns
        lost.unlink()
        distance.unlink()
        self.assertEqual(self.benchmark(*FID_T).started, ["inception", "fid_t"])
        self.assertEqual(((sha_file(lost), sha_file(distance)), kept.stat().st_mtime_ns), (hashes, time))

    def test_images_are_not_needed_once_everything_is_measured(self):
        for image in self.benchmark(*FID_T).student.rglob("*.png"):
            image.unlink()
        self.assertEqual(self.benchmark(*FID_T).started, [])
        self.assertIn("generate", self.benchmark("preset=table1", "datasets=heldout").started)      # LPIPS reads them


class Validity(Case):
    def test_images_of_something_else_are_refused(self):
        self.benchmark(*FID_T)
        before = self.snapshot()
        self.fails("checkpoint_sha256: " + "c" * 60, *FID_T, weights_sha256="d" * 64)
        for text, option in (("sampler.guidance_scale: 4.5, now 5.0", "backbone.teacher.guidance_scale=5.0"),
                             ("sampler.steps: 50, now 20", "backbone.teacher.steps=20"),
                             ("resolution: 1024, now 512", "backbone.resolution=512"),
                             ("text.max_sequence_length: 300, now 120", "backbone.text.max_sequence_length=120"),
                             ("batch: 1, now 4", "images.teacher_batch=4"),
                             ("batch: 1, now 4", "images.student_batch=4"),
                             ("decode_batch: 1, now 2", "images.decode_batch=2"),
                             ("weights: ema, now raw", "inference.weights=raw")):
            with self.subTest(option):
                self.fails(text, *FID_T, option)
        file = self.data / datasets.PROMPTS["heldout"][0]
        file.write_text(file.read_text().replace("prompt 3", "prompt three"))
        self.fails("prompts_sha256", *FID_T)
        self.assertEqual(self.snapshot(), before)

    def test_a_folder_of_unknown_origin_is_refused(self):
        folder = self.root / "runs" / "benchmark" / "student" / "heldout"
        folder.mkdir(parents=True)
        (folder / "images.jsonl").write_text("{}\n")
        self.fails("is not an image set of this version", *FID_T)
        self.assertEqual([p.name for p in folder.iterdir()], ["images.jsonl"])

    def test_unrelated_options_change_nothing(self):
        self.benchmark("preset=table1", "datasets=coco")
        for option in ("gpus=[0,1]", "images.student_batch=1", "judge_memory_fraction=0.5", "train.wandb=false",
                       "optimizer.head_lr=1", "paths.coco_images=/elsewhere"):
            self.assertEqual(self.benchmark("preset=table1", "datasets=coco", option).started, [], option)

    def test_another_metric_version_recomputes_that_metric_only(self):
        self.benchmark("preset=table1", "datasets=coco")
        before = self.snapshot()
        with mock.patch.dict(inception.SETTINGS, batch=32):
            run = self.benchmark("preset=table1", "datasets=coco")
            status = {name: status for (_, name), (_, status) in self.cells("table1").items()}
        self.assertEqual(run.started, ["inception", "fid_t", "fid", "kid_t"])
        self.assertEqual(status, {"fid_t": "computed", "fid": "computed", "kid_t": "computed", "cmmd_t": "cached",
                                  "lpips_t": "cached"})
        after = self.snapshot()
        self.assertEqual([p for p in before if p.parent.name != "student" and after.get(p) != before[p]], [])

    def test_skipped_metrics_have_no_values(self):
        self.benchmark("preset=table1", "datasets=heldout")
        run = self.benchmark("preset=table1", "datasets=heldout", "skip=lpips")
        self.assertEqual(run.started, [])
        cells = self.cells("table1")
        self.assertEqual(cells["heldout", "lpips_t"], (None, "skipped"))
        self.assertEqual(cells["heldout", "fid_t"][1], "cached")
        table = (run.student / "table1.md").read_text()
        self.assertIn("skipped: LPIPS-T", table)
        self.assertIn("| skipped | – |", table)                # and no rank, which is over all metrics

    def test_a_failed_metric_is_reported_and_retried(self):
        self.fails("failed: clip", "preset=table1", "datasets=heldout", broken=("clip",))
        cells = self.cells("table1")
        self.assertEqual(cells["heldout", "cmmd_t"], (None, "failed"))
        self.assertEqual(cells["heldout", "kid_t"][1], "computed")
        run = self.benchmark("preset=table1", "datasets=heldout")
        self.assertEqual(run.started, ["clip", "cmmd_t"])
        self.assertEqual(self.cells("table1")["heldout", "cmmd_t"][1], "computed")

    def test_unmeasured_values_are_missing(self):
        self.benchmark("preset=table1", "datasets=heldout", "step=tables")
        self.assertEqual({status for _, status in self.cells("table1").values()}, {"missing"})

    def test_table_5(self):
        run = self.benchmark("preset=table5", "datasets=heldout")
        self.assertEqual(run.started, ["generate", "generate", "scores", "vqascore", "unifiedreward", "terravis"])
        self.assertEqual({name for _, name in self.cells("table5")}, set(benchmark.TABLE5))
        self.assertEqual({status for _, status in self.cells("table5").values()}, {"computed"})
        table = (run.student / "table5.md").read_text()
        self.assertIn("| **Teacher (this run)** |", table)
        self.assertIn("| **student (this run)** |", table)

    def test_functional_tests_are_kept_apart(self):
        run = self.benchmark("limit=6")
        self.assertEqual([p.name for p in (self.root / "runs" / "benchmark").iterdir()], ["smoke6"])
        for name in ("table1.md", "table5.md"):
            table = (run.student / name).read_text()
            self.assertIn("**FUNCTIONAL TEST** on 6 images", table)
            self.assertNotIn("DMD2", table)
            self.assertNotIn("ank", table)                         # neither ranks nor notes about them


class Files(Case):
    def setUp(self):
        super().setUp()
        run = self.benchmark(*FID_T)
        self.student, self.teacher = (common.ImageSet(folder / "heldout") for folder in (run.student, run.teacher))

    def test_damaged_features(self):
        path = self.student.result_file("inception", 0)
        good, x = path.read_bytes(), np.load(path)
        for text, data in (("NaN or infinite", np.where(np.arange(x.shape[1]) == 3, np.nan, x)),
                           ("numbers instead of", x[1:]), ("missing or damaged", None)):
            buffer = io.BytesIO(good[:100])
            if data is not None:
                np.save(buffer, data)
            path.write_bytes(buffer.getvalue())
            with self.subTest(text), self.assertRaises(SystemExit) as stopped:
                self.student.features("inception")
            self.assertIn(text, str(stopped.exception))
            self.assertIn("Delete it", str(stopped.exception))
        path.unlink()
        with self.assertRaises(SystemExit):
            self.student.features("inception")

    def test_results_must_be_numbers(self):
        for results in (np.full((5, 16), np.inf, np.float32), [{"aesthetic": float("nan")}] * 5):
            with self.assertRaises(SystemExit) as stopped:
                self.student.save("scores", 0, results)
            self.assertIn("not a finite number", str(stopped.exception))
        self.assertFalse(self.student.results("scores").exists())

    def test_pairs(self):
        common.check_paired(self.student, self.teacher)
        for field, value in (("uid", "laion65_99999"), ("prompt", "another prompt"), ("seed", 1)):
            other = common.ImageSet(self.teacher.folder)
            other.records[4][field] = value
            with self.subTest(field), self.assertRaises(SystemExit) as stopped:
                common.check_paired(self.student, other)
            self.assertIn(f"image 4 has {field}", str(stopped.exception))
        self.teacher.records.pop()
        with self.assertRaises(SystemExit):
            common.check_paired(self.student, self.teacher)

    def test_lpips_compares_images_of_the_same_prompt(self):
        for record in self.teacher.records:                       # whatever their files are called
            path = self.teacher.path(record)
            record["file"] = str(path.rename(path.with_name(f"teacher_{path.name}")))
        common.write_image_set(self.teacher.folder, self.teacher.records, self.teacher.source)

        class Difference(torch.nn.Module):                        # in the place of the LPIPS network
            def __init__(self, **_):
                super().__init__()

            def forward(self, x, y):
                return (x - y).abs().mean([1, 2, 3])
        with mock.patch.dict(sys.modules, lpips=Namespace(LPIPS=Difference)), \
                mock.patch.object(lpips, "torch_device", lambda: torch.device("cpu")):
            score = lpips.load_model(Namespace(teacher=self.teacher.folder))
            found = [x["lpips_t"] for x in score(self.student, self.student.records)]
        images = [np.stack([np.array(s.image(r), float) for r in s.records]) for s in (self.student, self.teacher)]
        np.testing.assert_allclose(found, np.abs(images[0] - images[1]).mean((1, 2, 3)) / 127.5, rtol=1e-5)


class Checkpoints(Case):
    """The real check of a student, which the stand-in benchmark leaves out."""

    def check(self, path, *options):
        cfg = config(f"paths.basis={self.basis}", f"inference.checkpoint={path}", *options)
        return benchmark.Benchmark(freeze(cfg), benchmark.make_plan(cfg)).checkpoint()

    def refused(self, text, *arguments):
        with self.assertRaises(SystemExit) as stopped:
            self.check(*arguments)
        self.assertIn(text, str(stopped.exception))

    def test_training_checkpoint(self):
        self.basis = self.root / "basis.npz"
        self.basis.write_text("basis")
        folder = self.root / "checkpoint-s000001-d000000"
        folder.mkdir()
        state, manifest = folder / "state.pt", folder / "manifest.json"
        torch.save({"format": FORMAT, "curriculum": {"nfe": 4}, "input_hashes": {"basis": sha_file(self.basis)}}, state)
        manifest.write_text(json.dumps({"files": {"state.pt": sha_file(state)}}))
        self.assertEqual(self.check(folder), (sha_file(state), sha_file(self.basis)))
        self.refused("use task=sana_4step", folder, "task=sana_1step")
        self.refused("no checkpoint at", folder / "nothing")
        with open(state, "ab") as f:                              # still loads, but is not what was saved
            f.write(b"\0")
        self.refused("is damaged", folder)
        manifest.write_text(json.dumps({"files": {"state.pt": sha_file(state)}}))
        self.basis.write_text("another basis")
        self.refused("is not the temporal basis", folder)
        manifest.unlink()
        self.refused("is not a BasisFlow checkpoint", folder)
        text = Path(self.root, "notes.safetensors")
        text.write_text("no weights")
        self.refused("is not a BasisFlow checkpoint", text)


if __name__ == "__main__":
    unittest.main()
