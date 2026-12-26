"""Turn summary.csv files into one Markdown table per dataset."""

from pathlib import Path

import pandas as pd

INTRO = """# Results by dataset

Each table is a separate test on different patients. Do not read a change between tables as progress from
one year to the next: the tumour types, hospitals and difficulty differ too.
"""


def write_report(results, out):
    """results: {heading: path to summary.csv}, in the order the tables should appear."""
    parts = [INTRO]
    for name, path in results.items():
        df = pd.read_csv(path, index_col="region")
        n = f" ({int(df['cases'].iloc[0])} test scans)" if "cases" in df else ""
        lines = [
            f"## {name}{n}\n",
            "| Region | Dice | 95% range | Worst case | HD95 (mm) |",
            "|---|---|---|---|---|",
        ]
        for region, r in df.iterrows():
            span = f"{r['dice_ci_low']:.3f}–{r['dice_ci_high']:.3f}"
            worst, hd = f"{r['dice_worst_case']:.3f}", f"{r['hd95_mm']:.1f}"
            lines.append(f"| {region} | {r['dice']:.3f} | {span} | {worst} | {hd} |")
        parts.append("\n".join(lines) + "\n")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print("Wrote", out)
