"""The results as Tables 1 and 5 of the paper print them, with the evaluated student as one more row.

Every value has a status:

    computed    by this command, also if it only finished what an earlier one had begun
    cached      by an earlier command, for the same images, metric and reference (metrics/identity.py)
    skipped     left out with skip=...; a result of an earlier run is not shown
    failed      its metric stopped with an error
    missing     not measured yet

Ranks.  The paper's rows are its printed numbers (``assets/benchmark/paper_tables.json``); the scores before rounding
are not available.  The paper ranked before it rounded, so a method that is printed like this run's value could stand
on either side of it.  Such a rank is approximate: it is shown as the middle of the possible ranks, with their range.
The gaps of Table 5 are differences of printed scores, in the paper as well, and their ranks are exact.
"""
from __future__ import annotations

import json
from pathlib import Path

from utils.io import atomic_write_text

PAPER = Path(__file__).resolve().parents[1] / "assets" / "benchmark" / "paper_tables.json"
DATASETS = {"heldout": "LAION-Aesthetic held-out 5K", "coco": "COCO 2014 30K"}
SHORT = {"heldout": "LAION", "coco": "COCO"}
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
OURS = "BasisFlow"                                       # the paper's row that this run is ranked in the place of


# ---------------------------------------------------------------------- result files -> numbers
def distance(path, name):
    """A finished distance in the unit of the tables, or None."""
    return json.loads(path.read_text())["value"] * SCALE.get(name, 1) if path.is_file() else None


def mean_score(images, metric, name, reference=None):
    """(mean over the images that have a score, number of images without one); (None, 0) while unfinished."""
    results = images.scores(metric, reference)
    values = [x[name] for x in results or [] if x[name] is not None]
    return sum(values) / len(values) * SCALE.get(name, 1) if values else None, len(results or []) - len(values)


def made_on(folder):
    """The GPUs and library versions that made the images of a set."""
    path = Path(folder) / "made_on.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return [json.loads(line) for line in dict.fromkeys(lines)]


# ---------------------------------------------------------------------- ranks
def rank(value, printed, decimals, higher=False):
    """(best, worst) possible rank of a value among methods that are known as printed only; 1 is the first."""
    half = 0.5 * 10 ** -decimals * (1 + 1e-9)
    ahead = sum((other - value if higher else value - other) > half for other in printed)
    return 1 + ahead, 1 + ahead + sum(abs(other - value) <= half for other in printed)


def gap_rank(value, printed):
    """Rank of a gap, which the paper computes from printed scores: equal gaps share the mean of their positions."""
    position = 1 + sum(other < value for other in printed) + sum(other == value for other in printed) / 2
    return position, position


def show_rank(ranks):
    """Mean over the metrics of a block; None in ``ranks``: a metric has no value."""
    if not ranks or None in ranks:
        return "–"
    best, worst = (sum(r[i] for r in ranks) / len(ranks) for i in (0, 1))
    return f"{best:.2f}" if best == worst else f"≈{(best + worst) / 2:.2f} [{best:.2f}–{worst:.2f}]"


# ---------------------------------------------------------------------- numbers -> tables
def show(cell, decimals):
    """A number of the paper, or a value of this run with its status."""
    if not isinstance(cell, dict):
        return f"{cell:.{decimals}f}"
    if cell["value"] is None:
        return cell["status"] if cell["status"] in ("skipped", "failed") else "–"
    return f"{cell['value']:.{decimals}f}"


def markdown(header, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *rows]) + "\n"


def statuses(cells, columns):
    found = {}
    for name, cell in cells.items():
        found.setdefault(cell["status"], []).append(columns[name][0])
    return "; ".join(f"{status}: {', '.join(names)}" for status, names in found.items())


def table1(paper, results):
    """The distances that were asked for, for every dataset.  -> Markdown"""
    test, speed = results["functional_test"], results["speed"]
    others = [m for m in paper if m != OURS]
    rows = [] if test else [[m if m != OURS else f"{m} (paper)", str(paper[m]["nfe"])] for m in paper]
    header, new = ["Method", "NFE"], [f"**{results['name']} (this run)**", str(results["nfe"])]
    if speed:
        header.append("Speed (ms)")
        new.append(show(speed, 0))
        for row, m in zip(rows, paper):
            row.append(str(paper[m]["speed_ms"]))
    for dataset, found in results["datasets"].items():
        cells = found["distances"]
        names, ranks = [k for k in DISTANCES if k in cells], []
        for k in names:
            column, decimals = DISTANCES[k]
            header.append(f"{SHORT[dataset]} {column}")
            new.append(show(cells[k], decimals))
            for row, m in zip(rows, paper):
                row.append(show(paper[m][dataset][k], decimals))
            value = cells[k]["value"]
            ranks.append(None if value is None else rank(value, [paper[m][dataset][k] for m in others], decimals))
        if not test and len(names) > 1:                   # the paper's rank is over all metrics of a dataset
            header.append(f"{SHORT[dataset]} Rank")
            new.append(show_rank(ranks))
            for row, m in zip(rows, paper):
                row.append(show(paper[m][dataset]["rank"], 2))
    return markdown(header, [*rows, new])


def table5(paper, results, dataset):
    """One dataset; every student cell is ``score (gap to its teacher)``.  -> Markdown"""
    test, cells = results["functional_test"], results["datasets"][dataset]["scores"]
    others = [m for m in paper if m not in ("Teacher", OURS)]
    rows = {} if test else {m: [m if m in others else f"{m} (paper)"] for m in paper}
    header, teacher, new = ["Method"], ["**Teacher (this run)**"], [f"**{results['name']} (this run)**"]
    for dimension, metrics in SCORES.items():
        ranks, gap_ranks = [], []
        for metric, (column, decimals) in metrics.items():
            header.append(column)
            t, s = cells["teacher"][metric], cells["student"][metric]
            gap = (None if None in (t["value"], s["value"]) else
                   round(abs(round(s["value"], decimals) - round(t["value"], decimals)), decimals))
            teacher.append(show(t, decimals))
            new.append(show(s, decimals) + ("" if gap is None else f" ({gap:.{decimals}f})"))
            for m, row in rows.items():
                printed = paper[m][metric]
                row.append(show(printed, decimals) if m == "Teacher" else
                           f"{printed[0]:.{decimals}f} ({printed[1]:.{decimals}f})")
            ranks.append(None if s["value"] is None else
                         rank(s["value"], [paper[m][metric][0] for m in others], decimals, higher=True))
            gap_ranks.append(None if gap is None else gap_rank(gap, [paper[m][metric][1] for m in others]))
        if not test:
            header.append(f"{dimension}: rank (gap rank)")
            teacher.append("")
            new.append(f"{show_rank(ranks)} ({show_rank(gap_ranks)})")
            for m, row in rows.items():
                row.append("" if m == "Teacher" else "{:.2f} ({:.2f})".format(*paper[m]["ranks"][dimension]))
    return markdown(header, [*rows.values(), teacher, new])


def other_teacher(printed, cells):
    """Where this run's teacher is more than two units of the last printed digit away from the paper's."""
    return [f"{column} ({cells[k]['value']:.{decimals}f}, paper {printed[k]:.{decimals}f})"
            for metrics in SCORES.values() for k, (column, decimals) in metrics.items()
            if cells[k]["value"] is not None and abs(cells[k]["value"] - printed[k]) > 2.5 * 10 ** -decimals]


def write(folder, results):
    """Write the tables of the preset and results_<preset>.json (unrounded).  -> the tables"""
    folder, paper, preset = Path(folder), json.loads(PAPER.read_text(encoding="utf-8")), results["preset"]
    datasets, texts = results["datasets"], {}
    test = ("**FUNCTIONAL TEST** on " + ", ".join(f"{found['images']} images of {DATASETS[d]}"
                                                  for d, found in datasets.items())
            + ". It shows that everything runs; the numbers cannot be compared with the paper or with a full "
              "evaluation.\n\n" if results["functional_test"] else "")
    paper_rows = [] if results["functional_test"] else [
        "Rows without \"this run\" repeat the paper. Its BasisFlow row belongs to the paper's 4-NFE checkpoint, which "
        "is not the released one (README, \"Available Checkpoints\")."]
    ranked = [] if results["functional_test"] else [
        f"Ranks: this run takes the place of the paper's {OURS} row among the seven other methods. ≈ marks an "
        "approximate rank: the paper ranked unrounded scores and only the printed ones are available, so a method that "
        "is printed like this run's value could stand before or after it. The brackets give the possible range."]
    if preset != "table5":
        notes = [*paper_rows]
        columns = {k for found in datasets.values() for k in found["distances"]}
        if len(columns) > 1:
            notes += ranked
        notes.append("FID-T compares with " + (
            "the published statistics of the teacher's images." if results["teacher_reference"] == "precomputed" else
            "images that the teacher made here, from the same prompts and noise."))
        speed = results["speed"]
        if speed and speed["value"] is not None:
            notes.append(f"Speed of this run ({speed['status']}): median over {speed['images']} images at batch size 1 "
                         f"on {speed['gpu']}; the paper used an RTX 5090.")
        notes += [f"{DATASETS[d]}: {statuses(found['distances'], DISTANCES)}." for d, found in datasets.items()]
        title = "FID-T" if len(columns) == 1 else "Table 1"
        texts["fid_t.md" if len(columns) == 1 else "table1.md"] = (
            f"# {title}: distance to the teacher\n\n{test}" + table1(paper["table1"], results)
            + "".join(f"\n- {n}" for n in notes) + "\n")
    if preset in ("table5", "all"):
        columns = {k: v for metrics in SCORES.values() for k, v in metrics.items()}
        notes = [*paper_rows, *ranked]
        text = f"# Table 5: image scores and their gap to the teacher\n\n{test}"
        for d, found in datasets.items():
            text += f"**{DATASETS[d]}**\n\n" + table5(paper["table5"][d], results, d) + "\n"
            other = other_teacher(paper["table5"][d]["Teacher"], found["scores"]["teacher"])
            if other and not test:
                notes.append(f"{DATASETS[d]}: the teacher of this run does not score like the paper's in "
                             f"{', '.join(other)}. The gaps of the paper's rows are measured from the paper's teacher, "
                             "so the gap ranks of these metrics are not comparable.")
            for who, cells in found["scores"].items():
                notes.append(f"{DATASETS[d]}, {who}: {statuses(cells, columns)}.")
                reasons = {"unified_reward": "had no readable final score", "terravis": "were judged not applicable"}
                notes += [f"{DATASETS[d]}, {who}: {cell['images_without_score']} images {reasons[k]} and are not part "
                          "of the mean." for k, cell in cells.items() if cell.get("images_without_score")]
        texts["table5.md"] = text + "\n".join(f"- {n}" for n in notes) + "\n"
    for name, text in texts.items():
        atomic_write_text(folder / name, text)
    atomic_write_text(folder / f"results_{preset}.json", json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    return list(texts.values())
