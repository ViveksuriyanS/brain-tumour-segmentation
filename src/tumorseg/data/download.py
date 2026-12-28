"""Fetch and unpack the BraTS 2021 dataset."""

import random
import re
import shutil
import tarfile
from contextlib import ExitStack
from pathlib import Path

from .files import link_or_copy


def _choose(items, limit, seed):
    return sorted(random.Random(seed).sample(items, limit)) if limit and limit < len(items) else items


def _check_dest(dest, ids):
    """A folder left over from a larger download would quietly add patients."""
    extra = {p.name for p in dest.glob("BraTS2021_*") if p.is_dir()} - set(ids)
    if extra:
        raise ValueError(f"{dest} already holds {len(extra)} other cases. Use a new --out folder.")


def download_brats(dest, limit=None, seed=42, source=None):
    """Fetch BraTS 2021 with kagglehub and unpack it (optionally a random subset of cases)."""
    if source is None:
        import kagglehub

        source = kagglehub.dataset_download("dschettler8845/brats-2021-task1")
    source, dest = Path(source), Path(dest)
    print("Dataset files:", source)
    dest.mkdir(parents=True, exist_ok=True)
    # Kaggle sometimes unzips files. Use one copy of a case if several kinds are there.
    loose = {p.name.split("_seg.nii")[0]: p for e in ("nii", "nii.gz") for p in source.rglob(f"*_seg.{e}")}
    archives = sorted(source.rglob("*.tar"), key=lambda p: -p.stat().st_size)
    with ExitStack() as stack:
        packed = _members([stack.enter_context(tarfile.open(a)) for a in archives])
        ids = _choose(sorted({*loose, *packed}), limit, seed)
        if not ids:
            raise FileNotFoundError(f"No BraTS cases (.tar or *_seg.nii files) under {source}")
        if limit and len(ids) < limit:
            print(f"Warning: only {len(ids)} cases were found, not {limit}")
        _check_dest(dest, ids)
        for i, cid in enumerate(ids):
            (dest / cid).mkdir(exist_ok=True)
            if cid in loose:
                _link(loose[cid], cid, dest / cid)
            else:
                _unpack(packed[cid], dest / cid)
            if i % 100 == 0:
                print(f"  ready {i + 1}/{len(ids)} cases", flush=True)
    print(f"{len(ids)} cases ready in {dest}")
    return dest


def _link(seg, cid, folder):
    for f in seg.parent.glob(f"{cid}_*.{seg.name.split('_seg.')[1]}"):
        link_or_copy(f, folder / f.name)


def _members(tars):
    """{case: {file name: (archive, entry)}}"""
    pattern, found = re.compile(r"(BraTS2021_\d+)_\w+\.nii\.gz$"), {}
    for tar in tars:
        for m in tar.getmembers():
            hit = pattern.search(m.name)
            if hit and m.isfile():
                found.setdefault(hit[1], {}).setdefault(Path(m.name).name, (tar, m))
    return found


def _unpack(files, folder):
    for name, (tar, m) in files.items():
        target = folder / name
        if not target.exists() or target.stat().st_size != m.size:
            with tar.extractfile(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
