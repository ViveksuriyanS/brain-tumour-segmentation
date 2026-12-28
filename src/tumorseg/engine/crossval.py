"""Adapt a trained model to a small dataset, and score every patient with a model that never saw them."""

import hashlib
import json
import random
from pathlib import Path

import pandas as pd
import torch

from ..data.cases import check_unseen, find_cases, patient_of
from ..data.files import read_scores, write_json
from ..data.preprocessing import prepare
from .evaluator import evaluate, summarise
from .inference import seen_ids
from .trainer import train


def make_folds(cases, cfg, folds):
    """Split patients into folds, spreading each data folder (e.g. tumour type) evenly."""
    patients = {}
    for c in cases:
        patients.setdefault(patient_of(c["id"], cfg["group_regex"]), []).append(c)
    if not 2 <= folds <= len(patients) or len(patients) < 4:
        raise ValueError(
            f"--folds must be 2 to {len(patients)} (the patients found). At least 4 patients are needed."
        )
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


def cross_validate(data_dir, cfg, init, work, out, folds=5, allow_seen=False):
    """Fine-tune once per fold from the same starting weights. Finished folds are skipped on a rerun."""
    work, out = Path(work), Path(out)
    cases = find_cases(data_dir, cfg)
    cache = work / "cache"  # shared by all folds
    cache.mkdir(parents=True, exist_ok=True)
    first = torch.load(init, map_location="cpu", weights_only=True)
    stats = first["stats"]
    if not allow_seen:  # every patient will be a test patient once
        for rule in {cfg["group_regex"], first["cfg"]["group_regex"]}:
            check_unseen(cases, seen_ids(init), rule)
    start = hashlib.sha256(Path(init).read_bytes()).hexdigest()
    for k, split in enumerate(make_folds(cases, cfg, folds)):
        w, o = work / f"fold{k}", out / f"fold{k}"
        w.mkdir(exist_ok=True)
        o.mkdir(parents=True, exist_ok=True)
        plan = json.loads(json.dumps(dict(split=split, start=start, cfg=cfg)))
        plan_file = o / "plan.json"
        if any(o.iterdir()) and (not plan_file.exists() or json.loads(plan_file.read_text()) != plan):
            raise ValueError(
                f"{o} was made with other patients, settings or weights. Use a new --out folder."
            )
        if not plan_file.exists():
            write_json(plan_file, plan)
        if (o / "test/summary.csv").exists():
            continue
        print(f"\n=== Fold {k + 1} of {folds} ===", {n: len(v) for n, v in split.items()}, flush=True)
        write_json(w / "splits.json", split)
        if stats:  # keep the scaling the starting model was trained with (CT)
            write_json(w / "stats.json", stats)
        prepare(data_dir, w, cfg, cache)
        train(w, cfg, o, init=init, cache=cache, allow_seen=allow_seen)
        evaluate(w, o / "best.pt", o / "test", figures=2, allow_seen=allow_seen)
        (o / "last.pt").unlink()  # large, and not needed once the fold is scored
    df = pd.concat(read_scores(out / f"fold{k}/test/per_case.csv").assign(fold=k) for k in range(folds))
    df["group"] = df["case"].map({c["id"]: folder(c) for c in cases})
    df.to_csv(out / "per_case.csv", index=False)
    results = {}
    for name, g in df.groupby("group"):
        results[name] = summarise(g.drop(columns=["fold", "group"]), cfg["group_regex"])
        results[name].to_csv(out / f"summary_{name}.csv")
        n = int(results[name]["cases"].iloc[0])
        print(f"\nCross-tested: {name}, {n} cases\n" + results[name].round(3).T.to_string())
    return results
