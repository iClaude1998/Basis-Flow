"""Presets, how the other options narrow them down, and options that make no sense."""
import os
import sys
import unittest
from unittest import mock

import benchmark
from metrics import assets, reference
from standins import Case, config
from utils.config import freeze

PROVIDE = assets.provide          # Case replaces it


def plan(*options):
    return benchmark.make_plan(config(*options))


class Presets(unittest.TestCase):
    def test_steps_metrics_and_environments(self):
        everything = ("inception", "clip", "lpips", "scores", "vqascore", "unifiedreward", "terravis")
        for preset, steps, metrics, environments in (
                ("smoke", "images round1 tables", everything[:1], {"main"}),
                ("fid_t", "images round1 tables", everything[:1], {"main"}),
                ("table1", "images speed round1 tables", everything[:3], {"main", "metrics"}),
                ("table5", "images round2 tables", everything[3:], {"metrics", "judges"}),
                ("all", "images speed round1 round2 tables", everything, {"main", "metrics", "judges"})):
            with self.subTest(preset):
                asked = plan(f"preset={preset}")
                self.assertEqual((asked.steps, asked.metrics), (tuple(steps.split()), metrics))
                self.assertEqual({benchmark.METRICS[m].environment for m in asked.metrics}, environments)
                self.assertEqual(asked.datasets, ("heldout", "coco"))
        self.assertEqual(plan(), plan("preset=all"))

    def test_the_teacher_is_replaced_by_statistics_for_the_full_fid_t_only(self):
        self.assertTrue(plan("preset=fid_t").precomputed)
        self.assertTrue(plan("preset=fid_t", "teacher_reference=precomputed").precomputed)
        for options in (["preset=fid_t", "teacher_reference=generate"], ["preset=fid_t", "limit=8"], ["preset=smoke"],
                        ["preset=table1"], ["preset=table5"], ["preset=all"]):
            self.assertFalse(plan(*options).precomputed, options)

    def test_other_options_narrow_a_preset_down(self):
        self.assertEqual(plan("preset=smoke").limit, benchmark.SMOKE_IMAGES)
        self.assertEqual(plan("preset=smoke", "limit=2").limit, 2)
        self.assertEqual(plan("preset=table1", "step=round1").steps, ("round1",))
        self.assertEqual(plan("preset=fid_t", "datasets=heldout").datasets, ("heldout",))
        self.assertEqual(plan("gpus=1").gpus, (1,))
        asked = plan("preset=table5", "skip=[terravis,lpips]")
        self.assertEqual((asked.metrics, asked.skipped), (("scores", "vqascore", "unifiedreward"), ("terravis",)))

    def test_photographs_are_needed_for_the_fid_of_coco_only(self):
        for needed, *options in ((False, "preset=fid_t"), (False, "preset=smoke"), (False, "preset=table5"),
                                 (False, "preset=table1", "datasets=heldout"),
                                 (False, "preset=table1", "skip=inception"),
                                 (True, "preset=table1"), (True, "preset=all", "datasets=coco")):
            run = benchmark.Benchmark(freeze(config(*options)), plan(*options))
            self.assertEqual(run.needs_photographs(), needed, options)

    def test_mistakes(self):
        for text, *options in (
                ("needs 2 images or more", "limit=0"), ("needs 2 images or more", "limit=-1"),
                ("needs 2 images or more", "limit=1"), ("needs 2 images or more", "limit=2.5"),
                ("needs 2 images or more", "limit=true"), ("needs 2 images or more", "limit=many"),
                ("covers a whole dataset", "limit=5000"), ("covers a whole dataset", "datasets=coco", "limit=30000"),
                ("at least one GPU", "gpus=[]"), ("each once", "gpus=[0,0]"), ("GPU number", "gpus=[-1]"),
                ("GPU number", "gpus=[one]"), ("does not exist", "preset=table2"),
                ("not part of preset=fid_t", "preset=fid_t", "step=round2"),
                ("not part of preset=table5", "preset=table5", "step=speed"), ("the metrics are", "skip=fid"),
                ("leaves nothing", "preset=fid_t", "skip=inception"), ("each once", "datasets=[]"),
                ("each once", "datasets=[coco,coco]"), ("both", "datasets=imagenet"),
                ("precomputed or generate", "teacher_reference=maybe"),
                ("preset=fid_t only", "preset=table1", "teacher_reference=precomputed"),
                ("preset=fid_t only", "preset=table5", "teacher_reference=precomputed"),
                ("compared with 8", "preset=fid_t", "limit=8", "teacher_reference=precomputed"),
                ("compared with 8", "preset=smoke", "teacher_reference=precomputed")):
            with self.subTest(options), self.assertRaises(SystemExit) as stopped:
                plan(*options)
            self.assertIn(text, str(stopped.exception))


class Resources(Case):
    """What a preset checks and downloads."""

    def needed(self, *options):
        """-> environments, downloads, whether the source of VQAScore is needed"""
        with mock.patch.object(assets, "provide", PROVIDE), mock.patch.object(assets, "fetch") as files, \
                mock.patch.object(assets, "model") as models, mock.patch.object(assets, "checkout") as source, \
                mock.patch.object(reference, "provide") as statistics, \
                mock.patch.object(assets, "check_environment") as environments:
            self.benchmark("step=prepare", *options)
        return ({c.args[0] for c in environments.call_args_list},
                {c.args[1].name for c in files.call_args_list} | {c.args[0] for c in models.call_args_list}
                | {c.args[0] for c in statistics.call_args_list}, source.called)

    def test_prepare_gets_what_the_preset_uses(self):
        inception, alexnet = "pt_inception-2015-12-05-6726825d.pth", "alexnet-owt-7be5be79.pth"
        self.assertEqual(self.needed("preset=fid_t", "datasets=heldout"), ({"main"}, {inception, "heldout"}, False))
        self.assertEqual(self.needed("preset=smoke"), ({"main"}, {inception}, False))
        self.assertEqual(self.needed("preset=table1"),
                         ({"main", "metrics"}, {inception, alexnet, "openai/clip-vit-large-patch14-336"}, False))
        environments, downloads, source = self.needed("preset=table5")
        self.assertEqual((environments, source), ({"metrics", "judges"}, True))
        self.assertFalse({inception, alexnet} & downloads)
        self.assertLessEqual({"google/gemma-4-31B-it", "THUDM/ImageReward", "zhiqiulin/clip-flant5-xxl"}, downloads)

    def test_problems_are_found_before_a_download(self):
        with mock.patch.object(assets, "provide") as downloads:
            (self.root / "assets" / "coco" / "val2014" / "COCO_val2014_000000000003.jpg").unlink()
            self.fails("COCO photograph 3 is not in", "preset=table1", "step=prepare")
            self.fails("8 GPUs are visible", "preset=fid_t", "teacher_reference=generate", "gpus=[8]")
            (self.root / "assets" / "model" / "model_index.json").unlink()
            self.fails("the base model is not at", "preset=fid_t", "step=prepare")
            with mock.patch.dict(sys.modules["metrics.inception"].PACKAGES, {"pytorch-fid": "0.0"}):
                self.fails("Needed: pytorch-fid==0.0", "preset=fid_t", "step=prepare")
        downloads.assert_not_called()

    def test_an_interrupted_download_of_a_model_is_noticed(self):
        folder = self.root / "model"
        folder.mkdir()
        (folder / "model.safetensors.index.json").write_text('{"weight_map": {"layer": "part-1.safetensors"}}')
        used = {"tokenizer": ("revision", ["*.json"], ""), "model": ("revision", ["*.json", "*.safetensors"], "")}
        with mock.patch.dict(assets.MODELS, used), \
                mock.patch("huggingface_hub.snapshot_download", return_value=str(folder)):
            self.assertEqual(assets.model("tokenizer"), str(folder))      # these weights are not needed
            with self.assertRaises(SystemExit) as stopped:
                assets.model("model")
            self.assertIn("is not complete (part-1.safetensors)", str(stopped.exception))

    def test_every_gpu_gets_a_process_with_its_share(self):
        run = self.benchmark("preset=smoke", "gpus=[1,0]", "limit=6")
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="4,6"), mock.patch("subprocess.Popen") as start:
            start.return_value.wait.side_effect = [0, 1, 0, 0]            # the second one fails
            self.assertFalse(benchmark.Benchmark.run(run, "inception", "images"))
        self.assertEqual([(call.args[0][2:], call.kwargs["env"]["CUDA_VISIBLE_DEVICES"]) for call in start.mock_calls
                          if call.args],
                         [(["metrics.inception", "images", "--num-workers", "2", "--worker", "0"], "6"),
                          (["metrics.inception", "images", "--num-workers", "2", "--worker", "1"], "4")])
        self.assertEqual(run.failed, {"inception"})


if __name__ == "__main__":
    unittest.main()
