"""Final scoring on the held-out test set, in the original scan geometry."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.cases import check_unseen, find_cases, patient_of
from ..data.files import write_json
from ..data.io import check_label
from ..metrics import bootstrap_ci, region_metrics
from ..visualisation import comparison_figure
from .inference import load_model, merge, predict_case, seen_ids


def evaluate(work, ckpt, out, tta=True, limit=None, figures=6, allow_seen=False):
    """Score the test patients that were set aside before training."""
    work = Path(work)
    ids = json.loads((work / "splits.json").read_text())["test"][:limit]
    cases = {c["id"]: c for c in json.loads((work / "cases.json").read_text())}
    return _score([cases[i] for i in ids], ckpt, out, None, tta, figures, "Held-out test set", allow_seen)


def evaluate_external(
    data_dir, data_cfg, ckpt, out, tta=True, limit=None, figures=6, work=None, allow_seen=False
):
    """Score a trained model on a different dataset, without retraining it.

    The dataset may number its labels differently, as long as its regions have the same names.
    With work, only that folder's held-out test scans are used, so two models can be compared on them.
    allow_seen is for datasets that share scan names with the training data by chance.
    """
    cases = find_cases(data_dir, data_cfg)
    if work:
        ids = set(json.loads((Path(work) / "splits.json").read_text())["test"])
        cases = [c for c in cases if c["id"] in ids]
        if not cases:
            raise ValueError(f"None of the test scans of {work} are in {data_dir}")
    cases = cases[:limit]
    return _score(cases, ckpt, out, data_cfg, tta, figures, "External test set", allow_seen)


def _score(cases, ckpt, out, data_cfg, tta, figures, title, allow_seen=False):
    if not cases:
        raise ValueError("There are no scans to score")
    out = Path(out)
    model, cfg, stats, dev = load_model(ckpt)
    if data_cfg:
        missing = set(cfg["regions"]) - set(data_cfg["regions"])
        if missing or len(cfg["channels"]) != len(data_cfg["channels"]):
            raise ValueError(f"The dataset does not match the model (missing regions: {sorted(missing)})")
    truth_cfg = data_cfg or cfg
    if not allow_seen:
        seen = seen_ids(ckpt)
        for rule in {truth_cfg["group_regex"], cfg["group_regex"]}:  # the model's names may differ
            check_unseen(cases, seen, rule)
    for case in cases:  # find problems now, not hours into the run
        check_label(case, truth_cfg)
        patient_of(case["id"], truth_cfg["group_regex"])
    _claim(out, ckpt, cases)
    rows = []
    for k, case in enumerate(cases):
        cid = case["id"]
        pred, img, spacing, _ = predict_case(model, cfg, stats, dev, case["images"], tta)
        true = check_label(case, truth_cfg)
        if data_cfg:
            true = merge(np.stack([np.isin(true, data_cfg["regions"][r]) for r in cfg["regions"]]), cfg)
        for r, vals in cfg["regions"].items():
            rows.append(
                dict(case=cid, region=r, **region_metrics(np.isin(pred, vals), np.isin(true, vals), spacing))
            )
        if k < figures:
            comparison_figure(img[-1], true, pred, cfg, f"{cid}: scan", out / f"{cid}.png")
        df = pd.DataFrame(rows)
        df.to_csv(out / "per_case.csv", index=False)  # saved as it goes, in case the run stops
        print(f"  tested {k + 1}/{len(cases)}", flush=True)
    summary = summarise(df, truth_cfg["group_regex"])
    summary.to_csv(out / "summary.csv")
    print(f"\n{title}, {len(cases)} cases\n" + summary.round(3).T.to_string())
    return summary


def _claim(out, ckpt, cases):
    """Keep one folder for one model and one set of scans, so results are never mixed or lost."""
    out.mkdir(parents=True, exist_ok=True)
    made_from = dict(
        model=hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(), scans=[c["id"] for c in cases]
    )
    note = out / "made_from.json"
    if (out / "per_case.csv").exists() and (not note.exists() or json.loads(note.read_text()) != made_from):
        raise ValueError(f"{out} holds scores of another model or other scans. Use a new --out folder.")
    write_json(note, made_from)
    (out / "summary.csv").unlink(missing_ok=True)  # written again once every scan is scored


def summarise(df, group_regex=None):
    """One row per region. Regions that are absent score 0 or 1, so their presence is reported too."""
    rows = {}
    for region, g in df.groupby("region", sort=False):
        who = np.array([patient_of(c, group_regex) for c in g["case"]])
        has = (g["volume_true_ml"] > 0).to_numpy()
        lo, hi = bootstrap_ci(g["dice"], who)
        p_lo, p_hi = bootstrap_ci(g["dice"][has], who[has])
        mean = g.mean(numeric_only=True)
        rows[region] = {
            "cases": len(g),
            "patients": len(set(who)),
            "dice": mean["dice"],
            "dice_ci_low": lo,
            "dice_ci_high": hi,
            "dice_worst_case": g["dice"].min(),
            "cases_with_region": int(has.sum()),
            "dice_if_present": g["dice"][has].mean(),
            "dice_if_present_ci_low": p_lo,
            "dice_if_present_ci_high": p_hi,
            **mean.drop("dice"),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("region")
