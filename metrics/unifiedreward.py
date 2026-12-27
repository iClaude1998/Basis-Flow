"""UnifiedReward: the 1-5 score that UnifiedReward-qwen-7b gives for prompt alignment and image quality.

    python -m metrics.unifiedreward --logs <dir> <image set> ...

An answer without a readable final score counts as "not scored": the image is left out of the mean and the table says
how many there were.
"""
import base64
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metrics import vllm_server
from metrics.assets import model
from metrics.common import run

REPO = "CodeGoat24/UnifiedReward-qwen-7b"
PARALLEL = 8                 # images judged at the same time
# the official point-score prompt, verbatim
QUESTION = """You are given a text caption and a generated image based on that caption. Your task is to evaluate this image based on two key criteria:
1. Alignment with the Caption: Assess how well this image aligns with the provided caption. Consider the accuracy of depicted objects, their relationships, and attributes as described in the caption.
2. Overall Image Quality: Examine the visual quality of this image, including clarity, detail preservation, color accuracy, and overall aesthetic appeal.
Extract key elements from the provided text caption, evaluate their presence in the generated image using the format: 'element (type): value' (where value=0 means not generated, and value=1 means generated), and assign a score from 1 to 5 after 'Final Score:'.
Your task is provided as follows:
Text Caption: [{prompt}]"""
SAMPLING = {"temperature": 0, "max_tokens": 512, "seed": 42}
SETTINGS = {"question": QUESTION, "sampling": SAMPLING, "input": "sides rounded to multiples of 28, lossless"}
PACKAGES = {"vllm": "0.33.0", "transformers": "5.20.2"}


def final_score(answer):
    found = re.findall(r"Final Score\s*:\s*([0-9]+(?:\.[0-9]+)?)(?![0-9.])", answer, flags=re.IGNORECASE)
    return float(found[0]) if len(found) == 1 and 1 <= float(found[0]) <= 5 else None


def png_url(image):
    """The image as the model's own processor resizes it (sides rounded to multiples of 28), losslessly."""
    image = image.resize([max(28, round(side / 28) * 28) for side in image.size])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def load_model(args):
    from openai import OpenAI
    generation = json.loads(Path(model(REPO), "generation_config.json").read_text())
    url = vllm_server.start(
        REPO, args,
        ["--max-num-seqs", "16", "--generation-config", "auto", "--limit-mm-per-prompt", '{"image":1,"video":0}',
         "--mm-processor-kwargs", '{"use_fast":false}', "--enforce-eager",
         "--logprobs-mode", "processed_logprobs"],
        {"VLLM_BATCH_INVARIANT": "1"})                    # an answer does not depend on concurrent requests
    client = OpenAI(base_url=url, api_key="none", timeout=300)

    def judge(images, r):
        content = [{"type": "image_url", "image_url": {"url": png_url(images.image(r))}},
                   {"type": "text", "text": QUESTION.format(prompt=r["prompt"])}]
        answer = client.chat.completions.create(
            model=REPO, messages=[{"role": "user", "content": content}], **SAMPLING,
            extra_body={"repetition_penalty": generation["repetition_penalty"],
                        "stop_token_ids": generation["eos_token_id"]}).choices[0].message.content or ""
        return {"unified_reward": final_score(answer), "answer": answer}

    def score(images, records):
        with ThreadPoolExecutor(PARALLEL) as pool:
            return list(pool.map(lambda r: judge(images, r), records))
    return score


if __name__ == "__main__":
    run("unifiedreward", __doc__, load_model, *vllm_server.ARGUMENTS)
