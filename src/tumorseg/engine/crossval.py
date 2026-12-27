"""Adapt a trained model to a small dataset, and score every patient with a model that never saw them."""

import json
import random
import re
from pathlib import Path

import pandas as pd

from ..data.cases import find_cases
from ..data.preprocessing import prepare
from .evaluator import evaluate, summarise
from .trainer import train


def make_folds(cases, cfg, folds):
    """Split patients into folds, spreading each data folder (e.g. tumour type) evenly."""
    patients = {}
    for c in cases:
        pid = re.search(cfg["group_regex"], c["id"])[1] if cfg["group_regex"] else c["id"]
        patients.setdefault(pid, []).append(c)
    by_folder = {}
    for pid, scans in sorted(patients.items()):
        by_folder.setdefault(folder(scans[0]), []).append(pid)
    order = []
    for name in sorted(by_folder):
        random.Random(cfg["seed"]).shuffle(by_folder[name])
        order += by_folder[name]
    tests, splits = [order[k::folds] for k in range(folds)], []
    for k, test in enumerate(tests):
        rest = [p for j, t in enumerate(tests) if j != k for p in t]
        random.Random(cfg["seed"] + k).shuffle(rest)
        n_val = max(1, round(len(rest) * cfg["split"][1]))
        parts = dict(train=rest[n_val:], val=rest[:n_val], test=test)
        splits.append({n: sorted(c["id"] for p in ps for c in patients[p]) for n, ps in parts.items()})
    return splits


def folder(case):
    return Path(case["label"]).parent.parent.name


def cross_validate(data_dir, cfg, init, work, out, folds=5):
    """Fine-tune once per fold from the same starting weights. Finished folds are skipped on a rerun."""
    work, out = Path(work), Path(out)
    cases = find_cases(data_dir, cfg)
    shared = work / "cache"
    shared.mkdir(parents=True, exist_ok=True)
    for k, split in enumerate(make_folds(cases, cfg, folds)):
        w, o = work / f"fold{k}", out / f"fold{k}"
        if (o / "test/summary.csv").exists():
            continue
        print(f"\n=== Fold {k + 1} of {folds} ===", {n: len(v) for n, v in split.items()}, flush=True)
        w.mkdir(exist_ok=True)
        if not (w / "cache").exists():
            (w / "cache").symlink_to(shared.resolve(), target_is_directory=True)
        (w / "splits.json").write_text(json.dumps(split))
        prepare(data_dir, w, cfg)
        train(w, cfg, o, init=init)
        evaluate(w, o / "best.pt", o / "test", figures=2)
        (o / "last.pt").unlink()  # large, and not needed once the fold is scored
    df = pd.concat(pd.read_csv(out / f"fold{k}/test/per_case.csv").assign(fold=k) for k in range(folds))
    df["group"] = df["case"].map({c["id"]: folder(c) for c in cases})
    df.to_csv(out / "per_case.csv", index=False)
    results = {}
    for name, g in df.groupby("group"):
        results[name] = summarise(g.drop(columns=["fold", "group"]))
        results[name].to_csv(out / f"summary_{name}.csv")
        n = int(results[name]["cases"].iloc[0])
        print(f"\nCross-tested: {name}, {n} cases\n" + results[name].round(3).T.to_string())
    return results
