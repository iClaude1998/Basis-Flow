"""Finished work is reused only where it is valid, and nothing that exists is overwritten or deleted."""
import io
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import benchmark
from metrics import common, inception
from standins import IMAGES, Case, config
from utils.checkpoint import FORMAT
from utils.config import freeze
from utils.io import sha_file

TABLE1 = ["generate", "generate", "speed", "inception", "clip", "lpips", "distances"]


class Resuming(Case):
    def test_the_second_run_computes_nothing(self):
        first = self.benchmark("preset=table1", "datasets=coco")
        self.assertEqual(first.started, TABLE1)
        cells = self.cells("table1")
        self.assertEqual({name for _, name in cells}, {"fid_t", "fid", "kid_t", "cmmd_t", "lpips_t"})
        self.assertEqual({status for _, status in cells.values()}, {"computed"})
        before = self.snapshot()
        second = self.benchmark("preset=table1", "datasets=coco")
        self.assertEqual(second.started, [])
        self.assertEqual(self.cells("table1"), {k: (value, "cached") for k, (value, _) in cells.items()})
        after = self.snapshot()
        tables = {"results_table1.json", "table1.md"}         # they show the new states
        self.assertEqual({p for p in after if before.get(p) != after[p]},
                         {p for p in after if p.name in tables})

    def test_an_interrupted_run_goes_on_where_it_stopped(self):
        whole = self.benchmark("preset=fid_t", "datasets=heldout", "teacher_reference=generate", "name=whole")
        self.fails("the student's images are not complete", "preset=fid_t", "datasets=heldout",
                   "teacher_reference=generate", interrupt_after=7)
        again = self.benchmark("preset=fid_t", "datasets=heldout", "teacher_reference=generate")
        self.assertEqual((whole.generated, again.generated), (2 * IMAGES, IMAGES - 7))
        self.assertEqual(self.cells("fid_t")["heldout", "fid_t"], self.cells("fid_t", "whole")["heldout", "fid_t"])
        # one lost shard of features: only that shard is computed again
        student = common.ImageSet(again.student / "heldout")
        lost, kept = (student.result_file("inception", i) for i in (1, 2))
        feature, time = sha_file(lost), kept.stat().st_mtime_ns
        lost.unlink()
        again = self.benchmark("preset=fid_t", "datasets=heldout", "teacher_reference=generate")
        self.assertEqual(again.started, ["inception"])
        self.assertEqual((sha_file(lost), kept.stat().st_mtime_ns), (feature, time))

    def test_images_are_not_needed_once_everything_is_read(self):
        run = self.benchmark("preset=fid_t", "datasets=heldout", "teacher_reference=generate")
        for image in run.student.rglob("*.png"):
            image.unlink()
        self.assertEqual(self.benchmark("preset=fid_t", "datasets=heldout", "teacher_reference=generate").started, [])
        # LPIPS reads the images again
        self.assertIn("generate", self.benchmark("preset=table1", "datasets=heldout").started)


class Validity(Case):
    def test_images_of_something_else_are_refused(self):
        options = ["preset=fid_t", "datasets=heldout", "teacher_reference=generate"]
        self.benchmark(*options)
        before = self.snapshot()
        self.fails("checkpoint_sha256: " + "c" * 60, *options, weights_sha256="d" * 64)
        for text, option in (("sampler.guidance_scale: 4.5, now 5.0", "backbone.teacher.guidance_scale=5.0"),
                             ("sampler.step_size: 0.02, now 0.05", "backbone.teacher.step_size=0.05"),
                             ("resolution: 1024, now 512", "backbone.resolution=512"),
                             ("text.max_sequence_length: 300, now 120", "backbone.text.max_sequence_length=120"),
                             ("batch: 1, now 4", "images.teacher_batch=4"),
                             ("batch: 1, now 4", "images.student_batch=4"),
                             ("decode_batch: 1, now 2", "images.decode_batch=2"),
                             ("weights: ema, now raw", "inference.weights=raw")):
            with self.subTest(option):
                self.fails(text, *options, option)
        file = self.root / "repository" / "assets" / "benchmark" / benchmark.PROMPTS["heldout"][0]
        file.write_text(file.read_text().replace("prompt 3", "prompt three"))
        self.fails("prompts_sha256", *options)
        self.assertEqual(self.snapshot(), before)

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
        self.assertEqual(run.started, ["inception", "distances"])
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
        self.assertEqual(run.started, ["clip", "distances"])
        self.assertEqual(self.cells("table1")["heldout", "cmmd_t"][1], "computed")

    def test_unmeasured_values_are_missing(self):
        self.benchmark("preset=table1", "datasets=heldout", "step=tables")
        self.assertEqual({status for _, status in self.cells("table1").values()}, {"missing"})

    def test_functional_tests_are_kept_apart(self):
        self.benchmark("preset=table1", "limit=6")
        self.assertEqual([p.name for p in (self.root / "runs" / "benchmark").iterdir()], ["smoke6"])
        table = (self.root / "runs" / "benchmark" / "smoke6" / "student" / "table1.md").read_text()
        self.assertIn("FUNCTIONAL TEST", table)
        self.assertNotIn("DMD2", table)
        self.assertNotIn("Rank", table)


class Files(Case):
    def images(self):
        run = self.benchmark("preset=fid_t", "datasets=heldout", "teacher_reference=generate")
        return common.ImageSet(run.student / "heldout"), common.ImageSet(run.teacher / "heldout")

    def test_damaged_features(self):
        student, _ = self.images()
        path = student.result_file("inception", 0)
        good, x = path.read_bytes(), np.load(path)
        for text, data in (("NaN or infinite", np.where(np.arange(x.shape[1]) == 3, np.nan, x)),
                           ("numbers instead of", x[1:]), ("missing or damaged", None)):
            if data is None:
                path.write_bytes(good[:100])
            else:
                buffer = io.BytesIO()
                np.save(buffer, data)
                path.write_bytes(buffer.getvalue())
            with self.subTest(text), self.assertRaises(SystemExit) as stopped:
                student.features("inception")
            self.assertIn(text, str(stopped.exception))
            self.assertIn("Delete it", str(stopped.exception))
        path.unlink()
        with self.assertRaises(SystemExit):
            student.features("inception")

    def test_results_must_be_numbers(self):
        student, _ = self.images()
        for results in (np.full((5, 16), np.inf, np.float32), [{"aesthetic": float("nan")}] * 5):
            with self.assertRaises(SystemExit) as stopped:
                student.save("scores", 0, results)
            self.assertIn("not a finite number", str(stopped.exception))
        self.assertFalse(student.results("scores").exists())

    def test_pairs(self):
        student, teacher = self.images()
        common.check_paired(student, teacher)
        for field, value in (("uid", "laion65_99999"), ("prompt", "another prompt"), ("seed", 1)):
            other = common.ImageSet(teacher.folder)
            other.records[4][field] = value
            with self.subTest(field), self.assertRaises(SystemExit) as stopped:
                common.check_paired(student, other)
            self.assertIn(f"image 4 has {field}", str(stopped.exception))
        other = common.ImageSet(teacher.folder)
        other.records.pop()
        with self.assertRaises(SystemExit):
            common.check_paired(student, other)


class Checkpoints(Case):
    """The real check of a student, which the stand-in benchmark leaves out."""

    def check(self, path, *options):
        cfg = config(f"paths.basis={self.basis}", f"inference.checkpoint={path}", *options)
        return benchmark.Benchmark(freeze(cfg), benchmark.plan(cfg)).checkpoint()

    def fails_with(self, text, *arguments):
        with self.assertRaises(SystemExit) as stopped:
            self.check(*arguments)
        self.assertIn(text, str(stopped.exception))

    def test_training_checkpoint(self):
        self.basis = self.root / "basis.npz"
        self.basis.write_text("basis")
        folder = self.root / "checkpoint-s000001-d000000"
        folder.mkdir()
        state = folder / "state.pt"
        torch.save({"format": FORMAT, "curriculum": {"nfe": 4}, "input_hashes": {"basis": sha_file(self.basis)}}, state)
        (folder / "manifest.json").write_text(json.dumps({"files": {"state.pt": sha_file(state)}}))
        self.assertEqual(self.check(folder), (folder, sha_file(state), sha_file(self.basis)))
        self.fails_with("use task=sana_4step", folder, "task=sana_1step")
        self.fails_with("no checkpoint at", folder / "nothing")
        with open(state, "ab") as f:                              # still loads, but is not what was saved
            f.write(b"\0")
        self.fails_with("is damaged", folder)
        self.basis.write_text("another basis")
        (folder / "manifest.json").write_text(json.dumps({"files": {"state.pt": sha_file(state)}}))
        self.fails_with("is not the temporal basis", folder)
        (folder / "manifest.json").unlink()
        self.fails_with("is not a BasisFlow checkpoint", folder)
        text = Path(self.root, "notes.safetensors")
        text.write_text("no weights")
        self.fails_with("is not a BasisFlow checkpoint", text)


if __name__ == "__main__":
    unittest.main()
