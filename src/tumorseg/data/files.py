"""Small file helpers that stay correct when a run is interrupted or repeated."""

import json
import os
import shutil
from pathlib import Path

import pandas as pd


def link_or_copy(src, target):
    """Point target at src. Copies where links are not allowed, such as on many Windows machines."""
    src, target = Path(src).resolve(), Path(target)
    if target.is_symlink() and target.resolve() != src:
        target.unlink()  # the data has moved since the last run
    if target.is_symlink():
        return
    if target.exists():
        a, b = src.stat(), target.stat()
        if a.st_size == b.st_size and abs(a.st_mtime - b.st_mtime) < 2:  # copy2 keeps the time
            return
    try:
        target.unlink(missing_ok=True)
        target.symlink_to(src)
    except OSError:
        part = target.with_name(target.name + ".part")
        shutil.copy2(src, part)
        os.replace(part, target)


def write_json(path, data, **kw):
    """Write the whole file or nothing, so an interrupted run never leaves half a file."""
    part = Path(path).with_name(Path(path).name + ".part")
    part.write_text(json.dumps(data, **kw), encoding="utf-8")
    os.replace(part, path)


def read_scores(path):
    """Scores of each scan. Names stay text, because pandas would turn 001 into 1."""
    return pd.read_csv(path, dtype={"case": str})
