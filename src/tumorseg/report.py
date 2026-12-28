"""Turn scores into Markdown tables, and compare two models on the same scans."""

from pathlib import Path

import pandas as pd

from .data.cases import patient_of
from .data.files import read_scores
from .metrics import bootstrap_ci

INTRO = """# Results by dataset

Each table is a separate test on different patients. Do not read a change between tables as progress from
one year to the next: the tumour types, hospitals and difficulty differ too.
"""


def write_report(results, out, force=False):
    """results: {heading: path to summary.csv}, in the order the tables should appear."""
    out = Path(out)
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists. Choose another --out, or add --force to replace it.")
    parts = [INTRO]
    for name, path in results.items():
        df = pd.read_csv(path, index_col="region")
        n = f" ({int(df['cases'].iloc[0])} test scans)" if "cases" in df else ""
        lines = [
            f"## {name}{n}\n",
            "| Region | Dice | 95% range | Worst case | HD95 (mm) | Scans with region | Dice, those scans |",
            "|---|---|---|---|---|---|---|",
        ]
        for region, r in df.iterrows():
            span = f"{r['dice_ci_low']:.3f}–{r['dice_ci_high']:.3f}"
            worst, hd = f"{r['dice_worst_case']:.3f}", f"{r['hd95_mm']:.1f}"
            has, there = "–", "–"  # summaries made by older versions lack these columns
            if "cases_with_region" in df:
                has, there = str(int(r["cases_with_region"])), f"{r['dice_if_present']:.3f}"
            lines.append(f"| {region} | {r['dice']:.3f} | {span} | {worst} | {hd} | {has} | {there} |")
        parts.append("\n".join(lines) + "\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print("Wrote", out)


def compare(before, after, out=None, group_regex=None):
    """Compare two per_case.csv files scan by scan, and say how sure the average change is."""
    old, new = read_scores(before), read_scores(after)
    both = old.merge(new, on=["case", "region"], suffixes=("_before", "_after"))
    if both.empty:
        raise ValueError("The two files have no scans in common")
    left_out = (set(old["case"]) | set(new["case"])) - set(both["case"])
    if left_out:
        print(f"{len(left_out)} scans are only in one file and were ignored")
    rows = {}
    for region, g in both.groupby("region", sort=False):
        change = g["dice_after"] - g["dice_before"]
        lo, hi = bootstrap_ci(change, [patient_of(c, group_regex) for c in g["case"]])
        rows[region] = dict(
            cases=len(g),
            dice_before=g["dice_before"].mean(),
            dice_after=g["dice_after"].mean(),
            change=change.mean(),
            change_ci_low=lo,
            change_ci_high=hi,
            better=int((change > 0).sum()),
            worse=int((change < 0).sum()),
            below_half_before=int((g["dice_before"] < 0.5).sum()),
            below_half_after=int((g["dice_after"] < 0.5).sum()),
        )
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("region")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out)
    print(table.round(3).T.to_string())
    return table
