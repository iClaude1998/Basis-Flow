"""FID-T from the published statistics of the teacher: the same number, and only where they apply."""
import io
import json
import unittest
from contextlib import redirect_stdout

import numpy as np

from metrics import reference
from metrics.assets import check_environment, fetch
from metrics.distances import frechet
from standins import DIMENSION, IMAGES, Case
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
        with redirect_stdout(io.StringIO()):
            self.assertAlmostEqual(frechet(a, b), calculate_frechet_distance(*a, *b), delta=1e-8 * frechet(a, b))
        self.assertAlmostEqual(frechet(a, a), 0, delta=1e-9)


class Published(Case):
    def test_same_value_without_teacher_images(self):
        self.publish("heldout")
        generated = self.benchmark(*OPTIONS, "teacher_reference=generate", "name=generated")
        self.assertEqual(generated.started, ["generate", "inception", "distances"])     # the teacher's part is there
        run = self.benchmark(*OPTIONS, f"paths.run_root={self.root / 'elsewhere'}")
        self.assertEqual((run.plan.reference, run.started), ("precomputed", ["generate", "inception", "distances"]))
        self.assertEqual(run.generated, IMAGES)                                          # the student's only
        self.assertFalse(run.teacher.exists())
        result = json.loads((run.student / "results_fid_t.json").read_text())
        expected = self.cells("fid_t", "generated")["heldout", "fid_t"][0]
        self.assertEqual(result["datasets"]["heldout"]["distances"]["fid_t"], {"value": expected, "status": "computed"})
        self.assertEqual(result["compared_with"]["heldout teacher"],
                         reference.metadata("heldout")["statistics"]["sha256"])
        self.assertEqual(result["config"]["backbone"]["teacher"]["guidance_scale"], 4.5)

    def test_both_references_have_results_of_their_own(self):
        self.publish("heldout")
        self.benchmark(*OPTIONS)
        run = self.benchmark(*OPTIONS, "teacher_reference=generate")
        self.assertEqual(run.started, ["distances"])
        self.assertEqual(len(list((run.student / "heldout" / "metrics" / "fid_t").iterdir())), 2)

    def test_statistics_of_another_protocol_are_refused(self):
        self.publish("heldout")
        for text, option in (("teacher.sampler.guidance_scale: 4.5, now 3.0", "backbone.teacher.guidance_scale=3.0"),
                             ("teacher.resolution: 1024, now 512", "backbone.resolution=512"),
                             ("teacher.batch: 1, now 4", "images.teacher_batch=4")):
            self.fails(text, *OPTIONS, option)
            self.fails("teacher_reference=generate", *OPTIONS, option)
        prompts = self.root / "repository" / "assets" / "benchmark" / "laion_heldout_5k.txt"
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

    def test_contents_of_a_statistics_file(self):
        mu, sigma = np.zeros(DIMENSION), np.eye(DIMENSION)
        asymmetric = sigma.copy()
        asymmetric[0, 1] = 1
        path = self.root / "statistics.npz"
        for text, arrays in (("expected float64", {"mu": mu.astype(np.float32), "sigma": sigma}),
                             ("expected float64", {"mu": mu[1:], "sigma": sigma}),
                             ("NaN or infinite", {"mu": mu, "sigma": sigma * np.nan}),
                             ("not a covariance matrix", {"mu": mu, "sigma": asymmetric}),
                             ("not a statistics file", {"mean": mu})):
            np.savez(path, **arrays)
            with self.subTest(text), self.assertRaises(SystemExit) as stopped:
                reference.load(path)
            self.assertIn(text, str(stopped.exception))
        reference.save(path, mu, sigma)
        np.testing.assert_array_equal(reference.load(path)[1], sigma)


class Environments(unittest.TestCase):
    def test_interpreter(self):
        import sys
        check_environment("main", sys.executable, ["inception"])
        with self.assertRaises(SystemExit) as stopped:
            check_environment("metrics", "/no/such/python", ["clip"])
        self.assertIn("metrics/requirements/metrics.txt", str(stopped.exception))

    def test_download_needs_the_right_file(self):
        with self.assertRaises(SystemExit) as stopped:
            fetch("file:///no/such/file", "/no/such/folder/../file", "0" * 64)
        self.assertIn("could not be downloaded", str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
