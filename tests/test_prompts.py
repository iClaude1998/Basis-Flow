"""The published prompts and noise seeds are exactly the ones that benchmark.py uses."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from metrics import datasets, identity, reference

IMAGES = {"heldout": 5000, "coco": 30000}
FIRST_SEED = {"heldout": "3366810204509700677", "coco": "278945729244029771"}


class Prompts(unittest.TestCase):
    def test_every_published_record(self):
        for dataset, folder in reference.FOLDERS.items():
            with self.subTest(dataset):
                published = (datasets.FOLDER / folder / "prompts_and_seeds.jsonl").read_bytes()
                metadata, used = reference.metadata(dataset), datasets.prompt_records(dataset)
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
        records = datasets.prompt_records("heldout", 1)
        seed = records[0]["seed"]
        self.assertNotEqual(int(float(seed)), seed)
        self.assertEqual(json.loads(identity.manifest(records))["seed"], str(seed))

    def test_prompt_file(self):
        """The last prompt survives a missing final newline, and white space inside a prompt is kept."""
        prompts = ["two  spaces", "a\ttab", " a space before", "the last one "]
        for ending in ("\n", ""):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(datasets, "FOLDER", Path(folder)):
                Path(folder, datasets.PROMPTS["coco"][0]).write_text("\n".join(prompts) + ending, encoding="utf-8")
                self.assertEqual(datasets.read_prompts("coco"), prompts)


if __name__ == "__main__":
    unittest.main()
