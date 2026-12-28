"""Find labelled cases and split them by patient."""

import json
import random
import re
from pathlib import Path


def patient_of(case_id, group_regex=None):
    """The patient behind a scan name. Without a pattern, every scan is its own patient."""
    if not group_regex:
        return case_id
    hit = re.search(group_regex, case_id)
    if not hit:
        raise ValueError(f"'{case_id}' does not match the config's group_regex: {group_regex}")
    return hit[1]


def check_unseen(cases, seen, group_regex=None):
    """Stop if a patient in cases was already used to train the model or to choose it."""

    def patient(cid):
        hit = re.search(group_regex, cid) if group_regex else None
        return hit[1] if hit else cid

    known = {patient(s) for s in seen}
    if shared := sorted({c["id"] for c in cases if patient(c["id"]) in known}):
        raise ValueError(
            f"{len(shared)} test scans come from patients used to train this model, e.g. {shared[0]}"
        )


def find_cases(data_dir, cfg):
    data_dir, cases = Path(data_dir), {}
    if cfg["layout"] == "brats":
        sep = cfg["separator"]
        # Kaggle unzips .nii.gz files to .nii, so accept both.
        for seg in sorted([*data_dir.rglob(f"*{sep}seg.nii.gz"), *data_dir.rglob(f"*{sep}seg.nii")]):
            ext = ".nii.gz" if seg.name.endswith(".gz") else ".nii"
            cid = seg.name[: -len(f"{sep}seg{ext}")]
            imgs = [seg.with_name(f"{cid}{sep}{c}{ext}") for c in cfg["channels"]]
            absent = [p.name for p in imgs if not p.exists()]
            if absent:
                print(f"  skipping {cid}: missing {absent}")
                continue
            if cid in cases:
                raise ValueError(f"{cid} was found twice: {cases[cid]['label']} and {seg}")
            cases[cid] = dict(id=cid, images=[str(p) for p in imgs], label=str(seg))
    else:
        meta = json.loads((data_dir / "dataset.json").read_text())
        if "training" not in meta:
            raise ValueError("dataset.json needs a 'training' list (Medical Segmentation Decathlon format)")
        for item in meta["training"]:
            cid = Path(item["image"]).name.replace(".nii.gz", "")
            if cid in cases:
                raise ValueError(f"{cid} is listed twice in dataset.json")
            cases[cid] = dict(
                id=cid, images=[str(data_dir / item["image"])], label=str(data_dir / item["label"])
            )
    if not cases:
        raise FileNotFoundError(f"No labelled cases found in {data_dir} (layout={cfg['layout']})")
    return [cases[k] for k in sorted(cases)]


def make_splits(cases, cfg):
    """Split by patient, so no patient appears in two sets."""
    groups = {}
    for c in cases:
        groups.setdefault(patient_of(c["id"], cfg["group_regex"]), []).append(c["id"])
    keys = sorted(groups)
    if len(keys) < 5:
        raise ValueError(f"Need at least 5 patients to split; found {len(keys)}")
    random.Random(cfg["seed"]).shuffle(keys)
    n_val = max(1, round(len(keys) * cfg["split"][1]))
    n_test = max(1, round(len(keys) * cfg["split"][2]))
    parts = dict(test=keys[:n_test], val=keys[n_test : n_test + n_val], train=keys[n_test + n_val :])
    return {k: sorted(i for g in v for i in groups[g]) for k, v in parts.items()}
