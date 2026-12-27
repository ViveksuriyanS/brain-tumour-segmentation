"""Find labelled cases and split them by patient."""

import json
import random
import re
from pathlib import Path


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
            cases[cid] = dict(id=cid, images=[str(p) for p in imgs], label=str(seg))
    else:
        for item in json.loads((data_dir / "dataset.json").read_text())["training"]:
            cid = Path(item["image"]).name.replace(".nii.gz", "")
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
        g = re.search(cfg["group_regex"], c["id"])[1] if cfg["group_regex"] else c["id"]
        groups.setdefault(g, []).append(c["id"])
    keys = sorted(groups)
    if len(keys) < 5:
        raise ValueError(f"Need at least 5 patients to split; found {len(keys)}")
    random.Random(cfg["seed"]).shuffle(keys)
    n_val = max(1, round(len(keys) * cfg["split"][1]))
    n_test = max(1, round(len(keys) * cfg["split"][2]))
    parts = dict(test=keys[:n_test], val=keys[n_test : n_test + n_val], train=keys[n_test + n_val :])
    return {k: sorted(i for g in v for i in groups[g]) for k, v in parts.items()}
