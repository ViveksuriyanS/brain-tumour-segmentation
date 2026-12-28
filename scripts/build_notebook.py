"""Write notebooks/brats_kaggle.ipynb. Edit the cells here, then run this script."""

import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=text.strip()))


def code(text):
    CELLS.append(dict(cell_type="code", metadata={}, source=text.strip(), outputs=[], execution_count=None))


md("""
# Brain tumour segmentation on BraTS 2021
Finds tumour regions in 3D MRI. Research and learning only, not for diagnosis.

**Before you run:** add the dataset `dschettler8845/brats-2021-task1` as an input, set the accelerator to
**GPU T4**, and switch Internet on.
""")
code("""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/ViveksuriyanS/brain-tumour-segmentation"
DEMO = False  # True = synthetic scans, to check everything in a few minutes without a GPU
LIMIT = 250  # number of patients; None = all 1,251
ITERATIONS = 25000  # lower it for a first look, e.g. 3000
MAX_HOURS = 8  # saves and stops before Kaggle ends the session

KAGGLE = Path("/kaggle/working").exists()
SAVE = Path("/kaggle/working" if KAGGLE else ".").resolve()  # kept after the session
TEMP = Path("/kaggle/temp" if KAGGLE else "./temp").resolve()  # large, deleted afterwards
TEMP.mkdir(parents=True, exist_ok=True)
""")
code("""
def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


local = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src/tumorseg").exists()), None)
code_dir = local or TEMP / "repo"  # use this checkout if there is one, otherwise clone
if not code_dir.exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(code_dir)], check=True)
pip("-e", str(code_dir))
sys.path.insert(0, str(code_dir / "src"))

import torch

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
assert DEMO or torch.cuda.is_available(), "Switch on a GPU in the notebook settings, or set DEMO = True"
""")
md("""
## Data
Unpacks the scans, splits them **by patient** into train, validation and test, and caches them.
""")
code("""
from tumorseg.config import load_config
from tumorseg.data import synthetic
from tumorseg.data.download import download_brats
from tumorseg.data.preprocessing import prepare

if DEMO:
    cfg = load_config(code_dir / "configs/demo.yaml")
    data = TEMP / "demo"
    synthetic.make_brats(data)
else:
    cfg = load_config(code_dir / "configs/brats2021.yaml")
    cfg["iterations"] = ITERATIONS
    data = download_brats(TEMP / f"brats_n{LIMIT or 'all'}", limit=LIMIT)  # uses kagglehub
tag = "demo" if DEMO else f"n{LIMIT or 'all'}"
work, run = TEMP / f"work_{tag}", SAVE / f"run_{tag}"
splits = prepare(data, work, cfg)
""")
md("""
## Resume (optional)
To continue an earlier session: save that notebook version, add its output here as an input, and put the path to
its `run_...` folder below. Keep `LIMIT` and `ITERATIONS` the same.
""")
code("""
PREVIOUS = None  # e.g. "/kaggle/input/my-notebook/run_n250"
if PREVIOUS:
    shutil.copytree(PREVIOUS, run, dirs_exist_ok=True)
""")
md("## Train")
code("""
from tumorseg.engine.trainer import train

finished = train(work, cfg, run, max_hours=MAX_HOURS)
""")
code("""
import matplotlib.pyplot as plt
import pandas as pd

%matplotlib inline
log = pd.read_csv(run / "log.csv")
ax = log.plot(x="iteration", y=list(cfg["regions"]), figsize=(7, 3.5), marker="o")
ax.set(ylabel="Validation Dice", ylim=(0, 1), title="Learning curve")
plt.show()
""")
md("""
## Final test
These patients were never used for training or for choosing the model. Run this **once**, when training has finished.

Report **Dice**. Compare `voxel_accuracy` with `accuracy_if_predicting_nothing` to see why accuracy means little here.
""")
code("""
from IPython.display import Image, display

from tumorseg.engine.evaluator import evaluate

assert finished, "Training stopped early. Resume it first, so the test set is only scored once."
summary = evaluate(work, run / "best.pt", run / "test")
for p in sorted((run / "test").glob("*.png")):
    display(Image(str(p)))
""")
md("""
## Predict one patient
The mask keeps the scan's own geometry, so it opens on top of the MRI in 3D Slicer or ITK-SNAP.
""")
code("""
from tumorseg.data.cases import find_cases
from tumorseg.engine.inference import predict_to_file

case = next(c for c in find_cases(data, cfg) if c["id"] in splits["test"])
print(case["id"], predict_to_file(run / "best.pt", case["images"], SAVE / "example_mask.nii.gz"), "ml")
""")

for i, cell in enumerate(CELLS):
    cell["id"] = f"cell-{i}"
    cell["source"] = cell["source"].splitlines(keepends=True)
meta = dict(
    kernelspec=dict(name="python3", display_name="Python 3", language="python"),
    language_info=dict(name="python"),
)
out = Path(__file__).resolve().parents[1] / "notebooks/brats_kaggle.ipynb"
out.write_text(
    json.dumps(dict(cells=CELLS, metadata=meta, nbformat=4, nbformat_minor=5), indent=1, sort_keys=True)
    + "\n"
)
print("Wrote", out)
