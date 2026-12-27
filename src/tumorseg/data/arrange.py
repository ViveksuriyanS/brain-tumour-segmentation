"""Give other public datasets the BraTS file names the pipeline expects, using links where possible."""

import re
import shutil
from pathlib import Path

# mask: file that marks a usable case, with the case number in its path | scans: BraTS name -> original name
LAYOUTS = {
    "mu-glioma-post": dict(
        mask=r"PatientID_(\d+)_Timepoint_(\d+)_tumorMask\.nii(\.gz)?$",
        name="MU-{0}-{1}",
        scans=dict(t1n="brain_t1n", t1c="brain_t1c", t2w="brain_t2w", t2f="brain_t2f"),
        prefix="PatientID_{0}_Timepoint_{1}_",
    ),
    # Only the masks that people corrected by hand, resampled onto the scan's grid.
    "utsw-glioma": dict(
        mask=r"BT(\d+)/rtumorseg_manual_correction\.nii(\.gz)?$",
        name="UTSW-{0}",
        scans=dict(t1n="brain_t1", t1c="brain_t1ce", t2w="brain_t2", t2f="brain_flair"),
        prefix="",
    ),
}


def _link(src, target):
    if not target.exists():
        try:
            target.symlink_to(src.resolve())
        except OSError:
            shutil.copyfile(src, target)


def arrange(source, dest, kind):
    """Link every labelled scan of a known dataset into dest under BraTS-style names."""
    spec, dest, done = LAYOUTS[kind], Path(dest), 0
    for mask in sorted(Path(source).rglob("*.nii*")):
        hit = re.search(spec["mask"], mask.as_posix())
        if not hit:
            continue
        ext = ".nii.gz" if mask.name.endswith(".gz") else ".nii"
        cid = spec["name"].format(*hit.groups())
        scans = {
            k: mask.with_name(spec["prefix"].format(*hit.groups()) + v + ext)
            for k, v in spec["scans"].items()
        }
        absent = [p.name for p in scans.values() if not p.exists()]
        if absent:
            print(f"  skipping {cid}: missing {absent}")
            continue
        (dest / cid).mkdir(parents=True, exist_ok=True)
        for k, p in {**scans, "seg": mask}.items():
            _link(p, dest / cid / f"{cid}-{k}{ext}")
        done += 1
    if not done:
        raise FileNotFoundError(f"No {kind} cases found in {source}")
    print(f"{done} scans ready in {dest}")
    return dest
