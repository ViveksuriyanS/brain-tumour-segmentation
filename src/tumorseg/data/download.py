"""Fetch and unpack the BraTS 2021 dataset."""

import random
import re
import shutil
import tarfile
from pathlib import Path


def _choose(items, limit, seed):
    return sorted(random.Random(seed).sample(items, limit)) if limit and limit < len(items) else items


def _link_cases(segs, dest, limit, seed):
    """Point to files that are already unpacked, copying only where links are not allowed."""
    for seg in _choose(segs, limit, seed):
        cid = seg.name[: -len("_seg.nii.gz")]
        (dest / cid).mkdir(exist_ok=True)
        for f in seg.parent.glob(f"{cid}_*.nii.gz"):
            target = dest / cid / f.name
            if not target.exists():
                try:
                    target.symlink_to(f.resolve())
                except OSError:
                    shutil.copyfile(f, target)
    return dest


def download_brats(dest, limit=None, seed=42, source=None):
    """Fetch BraTS 2021 with kagglehub and unpack it (optionally a random subset of cases)."""
    if source is None:
        import kagglehub

        source = kagglehub.dataset_download("dschettler8845/brats-2021-task1")
    source, dest = Path(source), Path(dest)
    print("Dataset files:", source)
    dest.mkdir(parents=True, exist_ok=True)
    unpacked = sorted(source.rglob("*_seg.nii.gz"))
    if unpacked:
        return _link_cases(unpacked, dest, limit, seed)
    archives = sorted(source.rglob("*.tar"), key=lambda p: -p.stat().st_size)
    if not archives:
        raise FileNotFoundError(f"No .tar or *_seg.nii.gz files under {source}")
    pattern = re.compile(r"(BraTS2021_\d+)_\w+\.nii\.gz$")
    members = {}
    handles = [tarfile.open(a) for a in archives]
    for tar in handles:
        for m in tar.getmembers():
            hit = pattern.search(m.name)
            if hit and m.isfile():
                members.setdefault(hit[1], {}).setdefault(Path(m.name).name, (tar, m))
    ids = _choose(sorted(members), limit, seed)
    for i, cid in enumerate(ids):
        (dest / cid).mkdir(exist_ok=True)
        for fname, (tar, m) in members[cid].items():
            target = dest / cid / fname
            if not target.exists() or target.stat().st_size != m.size:
                with tar.extractfile(m) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        if i % 100 == 0:
            print(f"  unpacked {i + 1}/{len(ids)} cases", flush=True)
    for tar in handles:
        tar.close()
    print(f"{len(ids)} cases ready in {dest}")
    return dest
