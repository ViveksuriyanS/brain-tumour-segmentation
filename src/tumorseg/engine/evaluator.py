"""Final scoring on the held-out test set, in the original scan geometry."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.io import load_label
from ..metrics import bootstrap_ci, region_metrics
from ..visualisation import comparison_figure
from .inference import load_model, predict_case


def evaluate(work, ckpt, out, tta=True, limit=None, figures=6):
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model, cfg, stats, dev = load_model(ckpt)
    ids = json.loads((work / "splits.json").read_text())["test"][:limit]
    cases = {c["id"]: c for c in json.loads((work / "cases.json").read_text())}
    rows = []
    for k, cid in enumerate(ids):
        pred, img, spacing, _ = predict_case(model, cfg, stats, dev, cases[cid]["images"], tta)
        true = load_label(cases[cid]["label"])
        for r, vals in cfg["regions"].items():
            rows.append(
                dict(case=cid, region=r, **region_metrics(np.isin(pred, vals), np.isin(true, vals), spacing))
            )
        if k < figures:
            comparison_figure(img[-1], true, pred, cfg, f"{cid}: scan", out / f"{cid}.png")
        print(f"  tested {k + 1}/{len(ids)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_case.csv", index=False)
    summary = df.groupby("region", sort=False).mean(numeric_only=True)
    ci = {r: bootstrap_ci(g["dice"]) for r, g in df.groupby("region", sort=False)}
    summary.insert(1, "dice_ci_low", [ci[r][0] for r in summary.index])
    summary.insert(2, "dice_ci_high", [ci[r][1] for r in summary.index])
    summary.insert(3, "dice_worst_case", df.groupby("region", sort=False)["dice"].min())
    summary.to_csv(out / "summary.csv")
    print(f"\nHeld-out test set, {len(ids)} cases\n" + summary.round(3).T.to_string())
    return summary
