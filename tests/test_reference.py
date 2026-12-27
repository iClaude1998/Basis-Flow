"""FID-T from the published statistics of the teacher: the same number, and only where they apply."""
import contextlib
import io
import json
import sys
import unittest
from unittest import mock

import numpy as np

from metrics import distances, reference
from metrics.assets import check_environment
from metrics.distances import frechet
from standins import IMAGES, Case
from utils.io import sha_file

OPTIONS = ["preset=fid_t", "datasets=heldout"]


class Arithmetic(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = (rng.normal(size=(500, 24)) @ rng.normal(size=(24, 24)) + 1).astype(np.float32)
        self.y = (rng.normal(size=(400, 24)) @ rng.normal(size=(24, 24))).astype(np.float32)

    def test_mean_and_covariance(self):
        mu, sigma = reference.gaussian(self.x)
        x = self.x.astype(np.float64)
        self.assertEqual((mu.dtype, sigma.dtype), (np.float64, np.float64))
        np.testing.assert_allclose(mu, x.sum(0) / len(x), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sigma, (x - mu).T @ (x - mu) / (len(x) - 1), rtol=0, atol=1e-10)

    def test_frechet_distance_agrees_with_pytorch_fid(self):
        from pytorch_fid.fid_score import calculate_frechet_distance
        a, b = reference.gaussian(self.x), reference.gaussian(self.y)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertAlmostEqual(frechet(a, b), calculate_frechet_distance(*a, *b), delta=1e-8 * frechet(a, b))
        self.assertAlmostEqual(frechet(a, a), 0, delta=1e-9)


class Published(Case):
    def test_same_value_without_teacher_images(self):
        self.publish("heldout")
        generated = self.benchmark(*OPTIONS, "teacher_reference=generate", "name=generated")
        self.assertEqual(generated.started, ["generate", "inception", "fid_t"])         # the teacher's part is there
        run = self.benchmark(*OPTIONS, f"paths.run_root={self.root / 'elsewhere'}")
        self.assertEqual(run.started, ["generate", "inception", "fid_t"])
        self.assertEqual(run.generated, IMAGES)                                          # the student's only
        self.assertFalse(run.teacher.exists())
        result = json.loads((run.student / "results_fid_t.json").read_text())
        expected = self.cells("fid_t", "generated")["heldout", "fid_t"][0]
        self.assertEqual(result["datasets"]["heldout"]["distances"]["fid_t"], {"value": expected, "status": "computed"})
        self.assertEqual(result["teacher_reference"], "precomputed")
        self.assertEqual(result["compared_with"]["heldout teacher"],
                         reference.metadata("heldout")["statistics"]["sha256"])
        self.assertEqual(result["config"]["backbone"]["teacher"]["guidance_scale"], 4.5)

    def test_generated_statistics_are_kept_in_the_published_format(self):
        run = self.benchmark(*OPTIONS, "teacher_reference=generate")
        teacher = next(run.teacher.glob("heldout/metrics/inception/*/teacher_inception_stats.npz"))
        published = reference.load(self.publish("heldout"))
        np.testing.assert_array_equal(reference.load(teacher)[0], published[0])
        np.testing.assert_array_equal(reference.load(teacher)[1], published[1])

    def test_both_references_have_results_of_their_own(self):
        self.publish("heldout")
        self.benchmark(*OPTIONS)
        run = self.benchmark(*OPTIONS, "teacher_reference=generate")
        self.assertEqual(run.started, ["fid_t"])
        self.assertEqual(len(list((run.student / "heldout" / "metrics" / "fid_t").iterdir())), 2)

    def test_the_statistics_are_enough_for_fid_t_only(self):
        self.publish("heldout")
        student = self.benchmark(*OPTIONS).student / "heldout"
        for distance in ("kid_t", "cmmd_t", "fid"):
            command = ["distances", str(student), distance, "--published", "heldout"]
            with self.subTest(distance), mock.patch.object(sys, "argv", command), \
                    contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                distances.main()
            self.assertIn("enough for fid_t only", errors.getvalue())
            self.assertFalse((student / "metrics" / distance).exists())

    def test_statistics_of_another_protocol_are_refused(self):
        self.publish("heldout")
        for text, option in (("teacher.sampler.guidance_scale: 4.5, now 3.0", "backbone.teacher.guidance_scale=3.0"),
                             ("teacher.resolution: 1024, now 512", "backbone.resolution=512"),
                             ("teacher.batch: 1, now 4", "images.teacher_batch=4")):
            self.fails(text, *OPTIONS, option)
            self.fails("teacher_reference=generate", *OPTIONS, option)
        prompts = self.data / "laion_heldout_5k.txt"
        original = prompts.read_text()
        prompts.write_text(original.replace("prompt 3", "prompt three"))
        self.fails("prompts and seeds", *OPTIONS)
        prompts.write_text(original + "one more\n")
        self.fails(f"images: {IMAGES}, now {IMAGES + 1}", *OPTIONS)
        self.assertFalse((self.root / "runs" / "benchmark" / "student").exists())

    def test_damaged_statistics(self):
        file = self.publish("heldout")
        local = self.root / "assets" / "benchmark" / "laion_5k" / "teacher_inception_stats.npz"
        self.benchmark(*OPTIONS, "step=prepare")
        self.assertEqual(sha_file(local), sha_file(file))
        local.write_bytes(b"something else")
        self.fails("is damaged or another file", *OPTIONS)
        self.assertEqual(local.read_bytes(), b"something else")                          # left as it is
        local.unlink()
        file.write_bytes(file.read_bytes()[:-1])
        self.fails("did not give the expected file", *OPTIONS)
        file.unlink()
        self.fails("could not be downloaded", *OPTIONS)
        self.assertEqual(list(local.parent.iterdir()), [])


class Environments(unittest.TestCase):
    def test_interpreter(self):
        check_environment("main", sys.executable, ["inception"])
        with self.assertRaises(SystemExit) as stopped:
            check_environment("metrics", "/no/such/python", ["clip"])
        self.assertIn("metrics/requirements/metrics.txt", str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
