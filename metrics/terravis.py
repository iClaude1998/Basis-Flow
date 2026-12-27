"""TerraVis: world consistency of an image, 1 = no violation, judged by Gemma 4 31B.

    python -m metrics.terravis --logs <dir> <image set> ...

The official workflow asks the judge whether the image can be assessed at all, then for each of 18 kinds of
violation, then for the severity of those it found.  Images it rules not applicable get no score: they are left
out of the mean and the table says how many there were.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from metrics import vllm_server
from metrics.common import run

JUDGE = "google/gemma-4-31B-it"
PARALLEL = 8                 # images judged at the same time
SAMPLING = {"max_new_tokens": 256, "do_sample": False}
SETTINGS = {"source": "https://github.com/ShyFoo/TerraVis 25ea5797e11b05206e10e4ba5a421905abf19699",
            "sampling": SAMPLING, "seed": 42}
PACKAGES = {"vllm": "0.33.0", "transformers": "5.20.2", "terravis": "1.0.0"}


def load_model(args):
    for name in ("TERRAVIS_JUDGE_PROCS", "TERRAVIS_REMOTE_VLLM_ENDPOINTS", "TERRAVIS_COMPILE_JUDGE"):
        os.environ.pop(name, None)
    from terravis.scores.judges import RemoteVLLMJudge
    from terravis.scores.metrics.terravis_prompts import TERRAVIS_PROMPT
    from terravis.scores.metrics.terravis_score import TerraVisScoreModel
    url = vllm_server.start(
        JUDGE, args,
        ["--max-num-seqs", "32", "--generation-config", "vllm", "--attention-backend", "TRITON_ATTN",
         "--limit-mm-per-prompt", '{"image":1,"video":0,"audio":0}'],
        {"OMP_NUM_THREADS": "1"})
    judge = RemoteVLLMJudge(JUDGE, url, dict(SAMPLING))
    judge._chat_kwargs["seed"] = SETTINGS["seed"]
    terravis = TerraVisScoreModel(TERRAVIS_PROMPT, judge)

    def evaluate(path):
        result = terravis(str(path))
        value, details = result["score"], result["score_entries"]
        if value == "n/a" and details["eligibility"]["is_eligible"] is not False:
            raise RuntimeError(f"TerraVis: the judge gave no usable answer for {path}")
        return {"terravis": None if value == "n/a" else value,
                "violations": {v["violation_type"]: v["severity"] for v in details["violation_detections"]
                               if v["detected"]}}

    def score(images, records):
        with ThreadPoolExecutor(PARALLEL) as pool:
            return list(pool.map(lambda r: evaluate(images.path(r)), records))
    return score


if __name__ == "__main__":
    run("terravis", __doc__, load_model)
