"""The published prompts and noise seeds are exactly the ones that benchmark.py uses."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmark
from metrics import identity, reference

IMAGES = {"heldout": 5000, "coco": 30000}
FIRST_SEED = {"heldout": "3366810204509700677", "coco": "278945729244029771"}


class Prompts(unittest.TestCase):
    def test_every_published_record(self):
        for dataset, folder in reference.FOLDERS.items():
            with self.subTest(dataset):
                published = (reference.BENCHMARK / folder / "prompts_and_seeds.jsonl").read_bytes()
                metadata, used = reference.metadata(dataset), benchmark.prompt_records(dataset, None)
                records = [json.loads(line) for line in published.splitlines()]
                self.assertEqual(len(records), IMAGES[dataset])
                self.assertEqual(metadata["dataset"]["samples"], IMAGES[dataset])
                self.assertEqual([r["rank"] for r in records], list(range(IMAGES[dataset])))
                self.assertEqual([(r["uid"], r["prompt"], r["seed"]) for r in records],
                                 [(r["uid"], r["prompt"], str(r["seed"])) for r in used])
                self.assertEqual(len({r["uid"] for r in records}), IMAGES[dataset])
                self.assertEqual(records[0]["seed"], FIRST_SEED[dataset])
                self.assertEqual(hashlib.sha256(published).hexdigest(), metadata["manifest"]["sha256"])
                self.assertEqual(identity.manifest(used).encode(), published)

    def test_seeds_are_strings_because_doubles_would_round_them(self):
        seed = benchmark.prompt_records("heldout", 1)[0]["seed"]
        self.assertNotEqual(int(float(seed)), seed)
        self.assertEqual(json.loads(identity.manifest(benchmark.prompt_records("heldout", 1)))["seed"], str(seed))

    def test_prompt_file(self):
        """The last prompt survives a missing final newline, and white space inside a prompt is kept."""
        prompts = ["two  spaces", "a\ttab", " a space before", "the last one "]
        for ending in ("\n", ""):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(benchmark, "REPO", Path(folder)):
                file = Path(folder, "assets", "benchmark", benchmark.PROMPTS["coco"][0])
                file.parent.mkdir(parents=True)
                file.write_text("\n".join(prompts) + ending, encoding="utf-8")
                self.assertEqual(benchmark.read_prompts("coco"), prompts)


if __name__ == "__main__":
    unittest.main()
