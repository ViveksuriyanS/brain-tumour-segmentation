"""Final scoring on the held-out test set, in the original scan geometry."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.cases import find_cases
from ..data.io import load_label
from ..metrics import bootstrap_ci, region_metrics
from ..visualisation import comparison_figure
from .inference import load_model, merge, predict_case


def evaluate(work, ckpt, out, tta=True, limit=None, figures=6):
    """Score the test patients that were set aside before training."""
    work = Path(work)
    ids = json.loads((work / "splits.json").read_text())["test"][:limit]
    cases = {c["id"]: c for c in json.loads((work / "cases.json").read_text())}
    return _score([cases[i] for i in ids], ckpt, out, None, tta, figures, "Held-out test set")


def evaluate_external(data_dir, data_cfg, ckpt, out, tta=True, limit=None, figures=6, work=None):
    """Score a trained model on a different dataset, without retraining it.

    The dataset may number its labels differently, as long as its regions have the same names.
    With work, only that folder's held-out test scans are used, so two models can be compared on them.
    """
    cases = find_cases(data_dir, data_cfg)
    if work:
        ids = set(json.loads((Path(work) / "splits.json").read_text())["test"])
        cases = [c for c in cases if c["id"] in ids]
    cases = cases[:limit]
    return _score(cases, ckpt, out, data_cfg, tta, figures, "External test set")


def _score(cases, ckpt, out, data_cfg, tta, figures, title):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model, cfg, stats, dev = load_model(ckpt)
    if data_cfg:
        missing = set(cfg["regions"]) - set(data_cfg["regions"])
        if missing or len(cfg["channels"]) != len(data_cfg["channels"]):
            raise ValueError(f"The dataset does not match the model (missing regions: {sorted(missing)})")
        known = {0} | {v for vals in data_cfg["regions"].values() for v in vals}
    rows = []
    for k, case in enumerate(cases):
        cid = case["id"]
        pred, img, spacing, _ = predict_case(model, cfg, stats, dev, case["images"], tta)
        true = load_label(case["label"])
        if data_cfg:
            extra = set(np.unique(true).tolist()) - known
            if extra:
                raise ValueError(f"{cid}: label values {extra} are not in the config's regions")
            true = merge(np.stack([np.isin(true, data_cfg["regions"][r]) for r in cfg["regions"]]), cfg)
        for r, vals in cfg["regions"].items():
            rows.append(
                dict(case=cid, region=r, **region_metrics(np.isin(pred, vals), np.isin(true, vals), spacing))
            )
        if k < figures:
            comparison_figure(img[-1], true, pred, cfg, f"{cid}: scan", out / f"{cid}.png")
        print(f"  tested {k + 1}/{len(cases)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_case.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out / "summary.csv")
    print(f"\n{title}, {len(cases)} cases\n" + summary.round(3).T.to_string())
    return summary


def summarise(df):
    """Average per-patient scores into one row per region."""
    summary = df.groupby("region", sort=False).mean(numeric_only=True)
    ci = {r: bootstrap_ci(g["dice"]) for r, g in df.groupby("region", sort=False)}
    summary.insert(1, "dice_ci_low", [ci[r][0] for r in summary.index])
    summary.insert(2, "dice_ci_high", [ci[r][1] for r in summary.index])
    summary.insert(3, "dice_worst_case", df.groupby("region", sort=False)["dice"].min())
    summary.insert(0, "cases", df["case"].nunique())
    return summary
