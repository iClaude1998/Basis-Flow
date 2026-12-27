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
import json
from pathlib import Path

from utils.config import REPO
from utils.io import write_json, write_text

PAPER = REPO / "assets" / "benchmark" / "paper_tables.json"
DATASETS = {"heldout": ("LAION", "LAION-Aesthetic held-out 5K"), "coco": ("COCO", "COCO 2014 30K")}
DISTANCES = {                # value: (column, decimals); lower is better
    "fid_t": ("FID-T", 2), "fid": ("FID", 2), "kid_t": ("KID-T (×10³)", 3), "cmmd_t": ("CMMD-T", 4),
    "lpips_t": ("LPIPS-T", 3)}
SCORES = {                   # dimension: {value: (column, decimals)}; higher is better
    "Aesthetic quality": {"aesthetic": ("Aesthetic", 2)},
    "Human preference": {"pick_score": ("PickScore", 2), "hps_v2": ("HPSv2", 2), "image_reward": ("ImageReward", 2),
                         "unified_reward": ("UnifiedReward", 2)},
    "Image-text alignment": {"clip_score": ("CLIPScore", 2), "vqascore": ("VQAScore", 2)},
    "World consistency": {"terravis": ("TerraVis", 3)}}
COLUMNS = {**DISTANCES, **{k: v for metrics in SCORES.values() for k, v in metrics.items()}}
SCALE = {"kid_t": 1000, "hps_v2": 100}                   # table unit / unit of the result files
OURS, TEACHER, RUN = "BasisFlow", "Teacher", "this run"  # rows; the run is ranked in the place of the paper's BasisFlow
PAPER_ROWS = ("Rows without \"this run\" repeat the paper. Its BasisFlow row belongs to the paper's 4-NFE checkpoint, "
              "which is not the released one (README, \"Available Checkpoints\").")
RANKS = ("Ranks: this run takes the place of the paper's BasisFlow row among the seven other methods. ≈ marks an "
         "approximate rank: the paper ranked unrounded scores and only the printed ones are available, so a method "
         "that is printed like this run's value could stand before or after it. The brackets give the possible range.")
GAPS = ("Gaps are measured from the teacher of the same run or paper. Where the two teacher rows differ, a gap rank "
        "means little.")


def mean(scores, value):
    """``scores``: one dictionary per image.  -> (mean over the images that have a score, in the unit of the tables;
    number of images without one)"""
    numbers = [x[value] for x in scores if x[value] is not None]
    return sum(numbers) / len(numbers) * SCALE.get(value, 1) if numbers else None, len(scores) - len(numbers)


# ---------------------------------------------------------------------- ranks
def rank(value, printed, decimals, higher=False):
    """(best, worst) possible rank of a value among methods that are known as printed only; 1 is the first."""
    if value is None:
        return None
    half = 0.5 * 10 ** -decimals * (1 + 1e-9)
    ahead = sum((other - value if higher else value - other) > half for other in printed)
    return 1 + ahead, 1 + ahead + sum(abs(other - value) <= half for other in printed)


def gap_rank(value, printed):
    """Rank of a gap, which the paper computes from printed scores: equal gaps share the mean of their positions."""
    if value is None:
        return None
    position = 1 + sum(other < value for other in printed) + sum(other == value for other in printed) / 2
    return position, position


def show_rank(ranks):
    """Mean over the metrics of a block; None in ``ranks``: a metric has no value."""
    if None in ranks:
        return "–"
    best, worst = (sum(r[i] for r in ranks) / len(ranks) for i in (0, 1))
    return f"{best:.2f}" if best == worst else f"≈{(best + worst) / 2:.2f} [{best:.2f}–{worst:.2f}]"


# ---------------------------------------------------------------------- tables
class Table:
    """Markdown, filled column by column."""

    def __init__(self, paper, results):
        names = {**{m: f"{m} (paper)" if m in (OURS, TEACHER) else m for m in paper},
                 f"{TEACHER} {RUN}": f"**{TEACHER} ({RUN})**", RUN: f"**{results['name']} ({RUN})**"}
        self.header, self.rows = ["Method"], {row: [name] for row, name in names.items()}

    def add(self, title, cells):
        """``cells``: {row: text}"""
        self.header.append(title)
        for row, texts in self.rows.items():
            texts.append(cells.get(row, ""))

    def __str__(self):
        rows = [r for r in self.rows.values() if any(r[1:])]
        return "".join(f"| {' | '.join(row)} |\n" for row in [self.header, ["---"] * len(self.header), *rows])


def show(cell, decimals):
    """A value of this run, or why there is none."""
    if cell["value"] is None:
        return cell["status"] if cell["status"] in ("skipped", "failed") else "–"
    return f"{cell['value']:.{decimals}f}"


def table1(paper, results):
    """The distances that were asked for, for every dataset."""
    table = Table(paper, results)
    table.add("NFE", {**{m: str(p["nfe"]) for m, p in paper.items()}, RUN: str(results["nfe"])})
    if results["speed"]:
        table.add("Speed (ms)", {**{m: str(p["speed_ms"]) for m, p in paper.items()}, RUN: show(results["speed"], 0)})
    for dataset, found in results["datasets"].items():
        short, ranks = DATASETS[dataset][0], []
        for name, cell in found["distances"].items():
            column, decimals = DISTANCES[name]
            printed = {m: p[dataset][name] for m, p in paper.items()}
            table.add(f"{short} {column}", {**{m: f"{x:.{decimals}f}" for m, x in printed.items()},
                                            RUN: show(cell, decimals)})
            ranks.append(rank(cell["value"], [x for m, x in printed.items() if m != OURS], decimals))
        if paper and len(ranks) > 1:                      # the paper's rank is over all metrics of a dataset
            table.add(f"{short} Rank", {**{m: f"{p[dataset]['rank']:.2f}" for m, p in paper.items()},
                                        RUN: show_rank(ranks)})
    return str(table)


def table5(paper, results, dataset):
    """One dataset; every student cell is ``score (gap to its teacher)``."""
    table, cells = Table(paper, results), results["datasets"][dataset]["scores"]
    students = {m: p for m, p in paper.items() if m != TEACHER}
    others = [p for m, p in students.items() if m != OURS]
    for dimension, metrics in SCORES.items():
        ranks, gap_ranks = [], []
        for name, (column, decimals) in metrics.items():
            teacher, student = cells["teacher"][name], cells["student"][name]
            gap = None
            if None not in (teacher["value"], student["value"]):
                gap = round(abs(round(student["value"], decimals) - round(teacher["value"], decimals)), decimals)
            table.add(column, {
                **{m: f"{p[name]:.{decimals}f}" for m, p in paper.items() if m == TEACHER},
                **{m: f"{p[name][0]:.{decimals}f} ({p[name][1]:.{decimals}f})" for m, p in students.items()},
                f"{TEACHER} {RUN}": show(teacher, decimals),
                RUN: show(student, decimals) + ("" if gap is None else f" ({gap:.{decimals}f})")})
            ranks.append(rank(student["value"], [p[name][0] for p in others], decimals, higher=True))
            gap_ranks.append(gap_rank(gap, [p[name][1] for p in others]))
        if paper:
            table.add(f"{dimension}: rank (gap rank)", {
                **{m: "{:.2f} ({:.2f})".format(*p["ranks"][dimension]) for m, p in students.items()},
                RUN: f"{show_rank(ranks)} ({show_rank(gap_ranks)})"})
    return str(table)


# ---------------------------------------------------------------------- files
def statuses(cells):
    """E.g. "computed: FID-T, KID-T; skipped: LPIPS-T"."""
    names = {}
    for name, cell in cells.items():
        names.setdefault(cell["status"], []).append(COLUMNS[name][0])
    return "; ".join(f"{status}: {', '.join(columns)}" for status, columns in names.items())


def document(title, results, tables, notes):
    test = ""
    if results["functional_test"]:
        test = (f"**FUNCTIONAL TEST** on {min(d['images'] for d in results['datasets'].values())} images per dataset. "
                "It shows that everything runs; the numbers cannot be compared with the paper or with a full "
                "evaluation.\n\n")
    return f"# {title}\n\n{test}" + "\n".join(tables) + "\n" + "".join(f"- {note}\n" for note in notes)


def write(folder, results):
    """Write the tables of the preset, and results_<preset>.json with everything unrounded.  -> the tables"""
    preset, speed, texts = results["preset"], results["speed"], {}
    paper = json.loads(PAPER.read_text(encoding="utf-8"))
    if results["functional_test"]:                        # not compared with the paper
        paper = {"table1": {}, "table5": dict.fromkeys(DATASETS, {})}
    if preset != "table5":
        name, title = ("table1", "Table 1") if preset in ("table1", "all") else ("fid_t", "FID-T")
        notes = [] if results["functional_test"] else [PAPER_ROWS, RANKS] if name == "table1" else [PAPER_ROWS]
        notes.append("FID-T compares with " + ("the published statistics of the teacher's images."
                                               if results["teacher_reference"] == "precomputed" else
                                               "images that the teacher made here, from the same prompts and noise."))
        if speed and speed["value"] is not None:
            notes.append(f"Speed of this run ({speed['status']}): median over {speed['images']} images at batch size 1 "
                         f"on {speed['gpu']}; the paper used an RTX 5090.")
        notes += [f"{DATASETS[d][1]}: {statuses(found['distances'])}." for d, found in results["datasets"].items()]
        texts[name] = document(f"{title}: distance to the teacher", results, [table1(paper["table1"], results)], notes)
    if preset in ("table5", "all"):
        notes = [] if results["functional_test"] else [PAPER_ROWS, RANKS, GAPS]
        for d, found in results["datasets"].items():
            for who, cells in found["scores"].items():
                notes.append(f"{DATASETS[d][1]}, {who}: {statuses(cells)}.")
                notes += [f"{DATASETS[d][1]}, {who}: {cell['images_without_score']} images got no {COLUMNS[k][0]} and "
                          "are not part of its mean." for k, cell in cells.items() if cell.get("images_without_score")]
        texts["table5"] = document("Table 5: image scores and their gap to the teacher", results, [
            f"**{DATASETS[d][1]}**\n\n{table5(paper['table5'][d], results, d)}" for d in results["datasets"]], notes)
    for name, text in texts.items():
        write_text(Path(folder, f"{name}.md"), text)
    write_json(Path(folder, f"results_{preset}.json"), results)
    return list(texts.values())
