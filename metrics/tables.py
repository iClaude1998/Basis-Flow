"""Tables 1 and 5 of the paper, with the evaluated student as one more row.

The paper's own rows are its printed numbers (``assets/benchmark/paper_tables.json``).  The new row is ranked
as if it took the place of the paper's BasisFlow row, i.e. against the seven other distillation methods.
"""
from __future__ import annotations

import json
from pathlib import Path

from metrics.common import ImageSet
from utils.io import atomic_write_text

PAPER = Path(__file__).resolve().parents[1] / "assets" / "benchmark" / "paper_tables.json"
DATASETS = {"heldout": "LAION-Aesthetic held-out 5K", "coco": "COCO 2014 30K"}
DISTANCES = {                # metric: (column, decimals); lower is better
    "fid_t": ("FID-T", 2), "fid": ("FID", 2), "kid_t": ("KID-T (×10³)", 3), "cmmd_t": ("CMMD-T", 4),
    "lpips_t": ("LPIPS-T", 3)}
SCORES = {                   # dimension: {metric: (column, decimals)}; higher is better
    "Aesthetic quality": {"aesthetic": ("Aesthetic", 2)},
    "Human preference": {"pick_score": ("PickScore", 2), "hps_v2": ("HPSv2", 2), "image_reward": ("ImageReward", 2),
                         "unified_reward": ("UnifiedReward", 2)},
    "Image-text alignment": {"clip_score": ("CLIPScore", 2), "vqascore": ("VQAScore", 2)},
    "World consistency": {"terravis": ("TerraVis", 3)}}
SCALE = {"kid_t": 1000, "hps_v2": 100}                   # table unit / unit of the result files


# ---------------------------------------------------------------------- results -> numbers
def distances(folder):
    """{metric: value} of one image set; None = not measured."""
    images, result = ImageSet(folder), dict.fromkeys(DISTANCES)
    path = Path(folder) / "metrics" / "distances.json"
    if path.is_file():
        result.update({k: v * SCALE.get(k, 1) for k, v in json.loads(path.read_text()).items()})
    lpips = images.scores("lpips")
    if lpips:
        result["lpips_t"] = sum(x["lpips_t"] for x in lpips) / len(lpips)
    return result


def scores(folder):
    """({metric: mean}, {metric: number of images without a score}) of one image set."""
    images, means, unscored = ImageSet(folder), {}, {}
    files = {"scores": ("aesthetic", "pick_score", "hps_v2", "image_reward", "clip_score"), "vqascore": ("vqascore",),
             "unifiedreward": ("unified_reward",), "terravis": ("terravis",)}
    for file, metrics in files.items():
        results = images.scores(file)
        for metric in metrics:
            values = [x[metric] for x in results or [] if x[metric] is not None]
            means[metric] = sum(values) / len(values) * SCALE.get(metric, 1) if values else None
            if results and len(values) < len(results):
                unscored[metric] = len(results) - len(values)
    return means, unscored


# ---------------------------------------------------------------------- numbers -> tables
def rank(value, others, higher=False):
    """1 is best; equal values share the mean of their positions."""
    return 1 + sum(o > value if higher else o < value for o in others) + sum(o == value for o in others) / 2


def mean(values):
    return None if None in values else sum(values) / len(values)


def show(value, decimals):
    return "–" if value is None else f"{value:.{decimals}f}"


def markdown(header, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *rows]) + "\n"


def table1(paper, label, nfe, speed, measured, smoke):
    """``measured[dataset]`` from ``distances``.  -> Markdown"""
    header, columns = ["Method", "NFE", "Speed (ms)"], []
    baselines = [m for m in paper if m != "BasisFlow"]
    rows = [] if smoke else [[m if m in baselines else f"{m} (paper)", str(paper[m]["nfe"]), str(paper[m]["speed_ms"])]
                             for m in paper]
    new = [f"**{label}**", str(nfe), show(speed, 0)]
    for dataset, values in measured.items():
        metrics = [m for m in DISTANCES if m != "fid" or dataset == "coco"]
        name = dataset.replace("heldout", "LAION").replace("coco", "COCO")
        header += [f"{name} {DISTANCES[m][0]}" for m in metrics] + [f"{name} Rank"]
        for row, m in zip(rows, paper):
            row += [show(paper[m][dataset][k], DISTANCES[k][1]) for k in metrics] + [show(paper[m][dataset]["rank"], 2)]
        printed = {k: None if values[k] is None else round(values[k], DISTANCES[k][1]) for k in metrics}
        ranks = [None if v is None or smoke else rank(v, [paper[b][dataset][k] for b in baselines])
                 for k, v in printed.items()]
        new += [show(values[k], DISTANCES[k][1]) for k in metrics] + [show(mean(ranks), 2)]
    return markdown(header, [*rows, new])


def table5(paper, label, teacher, student, smoke):
    """One dataset; every student cell is ``score (gap to its teacher)``.  -> Markdown"""
    header, baselines = ["Method"], [m for m in paper if m not in ("Teacher", "BasisFlow")]
    rows = {} if smoke else {m: [m if m in baselines else f"{m} (paper)"] for m in paper}
    new_teacher, new = ["**Teacher (this run)**"], [f"**{label}**"]
    for dimension, metrics in SCORES.items():
        header += [column for column, _ in metrics.values()] + [f"{dimension}: rank (gap rank)"]
        ranks, gap_ranks = [], []
        for metric, (_, decimals) in metrics.items():
            for m, row in rows.items():
                score, gap = (paper[m][metric], None) if m == "Teacher" else paper[m][metric]
                row.append(show(score, decimals) + ("" if gap is None else f" ({show(gap, decimals)})"))
            t, s = (None if x[metric] is None else round(x[metric], decimals) for x in (teacher, student))
            gap = None if t is None or s is None else round(abs(s - t), decimals)
            new_teacher.append(show(t, decimals))
            new.append(f"{show(s, decimals)} ({show(gap, decimals)})")
            ranks.append(None if s is None or smoke else rank(s, [paper[b][metric][0] for b in baselines], higher=True))
            gap_ranks.append(None if gap is None or smoke else rank(gap, [paper[b][metric][1] for b in baselines]))
        for m, row in rows.items():
            row.append("" if m == "Teacher" else "{:.2f} ({:.2f})".format(*paper[m]["ranks"][dimension]))
        new_teacher.append("")
        new.append(f"{show(mean(ranks), 2)} ({show(mean(gap_ranks), 2)})")
    return markdown(header, [*rows.values(), new_teacher, new])


def write(folder, teacher_folder, datasets, label, nfe, limit):
    """Write table1.md, table5.md and results.json (unrounded values) from whatever is finished."""
    folder, teacher_folder, paper = Path(folder), Path(teacher_folder), json.loads(PAPER.read_text())
    speed_file = folder / "speed.json"
    speed = json.loads(speed_file.read_text()) if speed_file.is_file() else None
    smoke = f"SMOKE TEST on {limit} images: the numbers mean nothing.\n\n" if limit else ""
    measured = {d: distances(folder / d) for d in datasets}
    notes = ["Rows without \"this run\" are printed in the paper. Rank: mean rank over a dataset's metrics (Table 1) "
             "or over a dimension's metrics (Table 5) if this run takes the place of the paper's BasisFlow row."]
    if speed:
        notes.append(f"Speed of this run: median over {speed['images']} images at batch size 1 on {speed['gpu']}; the "
                     "paper used an RTX 5090.")
    text1 = (f"# Table 1: distance to the teacher\n\n{smoke}"
             + table1(paper["table1"], label, nfe, speed and speed["ms_per_image"], measured, smoke)
             + "".join(f"\n- {n}" for n in notes) + "\n")
    notes5 = [notes[0], "Scores that are equal as printed share a rank here. The paper ranked them before rounding, so "
              "its own ranks can differ by a fraction for the same printed scores."]
    text5, results5 = f"# Table 5: image scores and their gap to the teacher\n\n{smoke}", {}
    for d in datasets:
        (teacher, missing_t), (student, missing_s) = scores(teacher_folder / d), scores(folder / d)
        text5 += f"**{DATASETS[d]}**\n\n" + table5(paper["table5"][d], label, teacher, student, smoke) + "\n"
        results5[d] = {"teacher": teacher, "student": student, "unscored_teacher": missing_t,
                       "unscored_student": missing_s}
        for who, missing in (("the teacher", missing_t), ("this run", missing_s)):
            reasons = {"unified_reward": "had no readable final score", "terravis": "were judged not applicable"}
            notes5 += [f"{DATASETS[d]}, {who}: {n} images {reasons[m]} and are not part of the mean."
                       for m, n in missing.items()]
    text5 += "\n".join(f"- {n}" for n in notes5) + "\n"
    atomic_write_text(folder / "table1.md", text1)
    atomic_write_text(folder / "table5.md", text5)
    atomic_write_text(folder / "results.json", json.dumps(
        {"limit": limit, "nfe": nfe, "speed": speed, "table1": measured, "table5": results5}, indent=2) + "\n")
    return text1, text5
