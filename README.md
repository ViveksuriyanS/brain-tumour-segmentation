# Brain Tumour Segmentation (BraTS 2021)

[![CI](https://github.com/ViveksuriyanS/brain-tumour-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/ViveksuriyanS/brain-tumour-segmentation/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An end-to-end 3D deep learning pipeline that outlines brain tumours in MRI scans. The same code retrains on other
cancers by changing one config file.

> **Research and learning only. This is not a medical device.**

![Model output next to the reference label](docs/images/synthetic_demo.png)

*Output on **synthetic** test scans: brain MRI (top) and an organ CT set up automatically (bottom). These show that the
pipeline works, not how well it does on patients.*

## Highlights

- **Complete pipeline:** download, preprocessing, training, testing, single-patient prediction and a web app.
- **3D residual U-Net** in plain PyTorch, with deep supervision and mixed precision.
- **Reusable:** `tumorseg auto` reads a new dataset and writes its config (voxel size, patch size, network depth).
- **Honest evaluation:** patient-level splits, an untouched test set, confidence intervals and worst-case scores.
- **Tested:** automatic checks cover orientation, padding, patient leakage, resuming, the web app and full runs on
  synthetic scans, on Linux, Windows and macOS. Mixing training patients into a test is refused.

## How it works

```mermaid
flowchart LR
    A[Four MRI scans] --> B[Crop and normalise]
    B --> C[3D patches<br/>half centred on tumour]
    C --> D[Residual U-Net]
    D --> E[Overlapping windows<br/>and flip averaging]
    E --> F[Tumour mask<br/>in original geometry]
    F --> G[Dice, HD95,<br/>volumes, web app]
```

The model predicts the three regions scored in the BraTS challenge: **whole tumour** (WT, includes swelling),
**tumour core** (TC) and **enhancing tumour** (ET). See [docs/method.md](docs/method.md) for the design choices.

## Results

Dice measures overlap with the expert outline (0 = none, 1 = perfect).

| Model | Data | WT | TC | ET |
|---|---|---|---|---|
| This repository | 25 held-out patients, from a 250-patient subset | **0.920** | **0.915** | **0.873** |
| [BraTS 2021 winner](https://arxiv.org/abs/2112.04653) | BraTS 2021, challenge test set | 0.932 | 0.888 | 0.884 |

**These rows are not a like-for-like comparison.** The winner was scored on the official hidden test set, while this
model was scored on 25 patients from the public training data. Small differences between the rows mean little.

| This repository, in detail | WT | TC | ET |
|---|---|---|---|
| Dice (95% confidence interval) | 0.920 (0.891–0.945) | 0.915 (0.851–0.963) | 0.873 (0.812–0.921) |
| Worst patient, Dice | 0.693 | 0.381 | 0.342 |
| HD95, mm (lower is better) | 6.8 | 4.1 | 3.8 |
| Sensitivity | 0.915 | 0.921 | 0.896 |
| Precision | 0.933 | 0.923 | 0.867 |

Averages are good, but some patients are segmented poorly, as the worst-case row shows. The model was trained on 200
patients for 25,000 steps. Another 25 were set aside for validation, and 16 of them were used to choose the best
checkpoint. The run took 6 h 26 min on a Kaggle T4 GPU.

### Outside test: does it work in other hospitals?

The same model was tested, without retraining, on patients from Nigeria (BraTS-Africa) and Texas (UTSW-Glioma).

| Test set (Dice) | WT | TC | ET |
|---|---|---|---|
| BraTS 2021, 25 patients | 0.920 | 0.915 | 0.873 |
| BraTS-Africa, 95 glioma patients | 0.898 | 0.761 | 0.744 |
| BraTS-Africa, 51 patients with other tumours | 0.819 | 0.768 | 0.792 |
| UTSW-Glioma, 241 patients | 0.910 | 0.672 | 0.728 |
| UTSW-Glioma, only patients who have the region | 0.910 | 0.723 | 0.859 |

The whole tumour holds up well in glioma, but the core and enhancing tumour drop. In UTSW-Glioma, 61 patients have no
enhancing tumour, and marking even a speck there scores zero, so both averages are shown. Details:
[docs/results.md](docs/results.md). What went wrong, patient by patient: [docs/failure_analysis.md](docs/failure_analysis.md).

### Adapting the model

| Mean Dice, before → after more training | WT | TC | ET | Surgical cavity |
|---|---|---|---|---|
| BraTS-Africa, 95 glioma patients | 0.898 → **0.924** | 0.761 → **0.857** | 0.744 → **0.853** | – |
| BraTS-Africa, 51 patients with other tumours | 0.819 → **0.866** | 0.768 → **0.851** | 0.792 → **0.852** | – |
| Glioma after treatment, 62 scans from 20 patients | 0.681 → **0.833** | 0.526 → **0.720** | 0.633 → **0.730** | new: **0.636** |

Every patient was scored by a model that never trained on them. In Africa, patients with a badly missed region fell from 23
to 10 of 146, while the average on BraTS 2021 hardly changed. The after-treatment test is small, so its scores are uncertain.

To adapt a trained model to a small dataset, and score every patient with a model that never saw them:

```bash
tumorseg finetune --config configs/brats_africa_finetune.yaml --data data/brats_africa \
    --ckpt runs/brats/best.pt --work work/africa --out runs/africa_finetune
```

**Why not report accuracy?** Tumour fills a tiny part of a scan, so a model that finds *nothing* can still score
about 99% voxel accuracy. The evaluation prints that baseline alongside the real scores.

## Getting started

```bash
git clone https://github.com/ViveksuriyanS/brain-tumour-segmentation.git
cd brain-tumour-segmentation
pip install -e ".[app,dev]"
```

**Try it without a GPU or patient data** (a few minutes on a CPU):

```bash
tumorseg demo-data --out demo/data
tumorseg run --config configs/demo.yaml --data demo/data --work demo/work --out demo/run
```

**Train on BraTS 2021** (NVIDIA GPU needed):

```bash
tumorseg download --out data/brats --limit 250      # drop --limit for all 1,251 patients
tumorseg run --config configs/brats2021.yaml --data data/brats --work work/brats --out runs/brats
```

Repeat the `run` command to resume. No GPU? Use [notebooks/brats_kaggle.ipynb](notebooks/brats_kaggle.ipynb) on Kaggle.

**Use a trained model:**

```bash
tumorseg predict --ckpt runs/brats/best.pt --out mask.nii.gz \
    --images t1.nii.gz t1ce.nii.gz t2.nii.gz flair.nii.gz
tumorseg app --ckpt runs/brats/best.pt
```

## Other cancers

```bash
tumorseg auto --data data/Task03_Liver --out configs/liver.yaml
tumorseg run --config configs/liver.yaml --data data/Task03_Liver --work work/liver --out runs/liver
```

This works for 3D CT or MRI with expert outlines in
[Medical Segmentation Decathlon](http://medicaldecathlon.com/) format. Each cancer needs its own training run.
Details: [docs/new_dataset.md](docs/new_dataset.md).

## Other BraTS years

Scores for each dataset are kept in separate tables in [docs/results.md](docs/results.md).

| Dataset | Config | Notes |
|---|---|---|
| BraTS 2021 | `brats2021.yaml` | Adult glioma. The BraTS 2023 adult glioma set has the same patients |
| BraTS 2023: Africa, meningioma, metastases | `brats2023.yaml` | Use one dataset per run |
| BraTS 2024: adult glioma after treatment | `brats2024_post_treatment.yaml` | Adds a surgical cavity label |
| MU-Glioma-Post: adult glioma after treatment | `mu_glioma_post.yaml` | Open data with the BraTS 2024 labels |
| UTSW-Glioma: adult glioma before treatment | `utsw_glioma.yaml` | Open data, for an outside test |

The last two need `tumorseg arrange` first. See [docs/datasets.md](docs/datasets.md) for which datasets fit and why.

Test a trained model on another dataset without retraining it, then build the tables:

```bash
tumorseg external --config configs/brats2023.yaml --data data/brats_africa --ckpt runs/brats/best.pt --out runs/africa
tumorseg report --out runs/results.md \
    --result "BraTS 2021=runs/brats/test/summary.csv" --result "BraTS-Africa=runs/africa/summary.csv"
```

To compare two models on the same scans, with a confidence interval for the change:

```bash
tumorseg compare --before runs/africa/per_case.csv --after runs/africa_finetune/per_case.csv
```

Intervals resample patients, not scans. Add `--config` when a patient has several scans.

Check that no patient appears in both the training data and the outside test, because later BraTS sets reuse earlier scans.

## Project structure

```text
brain-tumour-segmentation/
├── .github/              tests, automatic code review and templates
├── configs/              one YAML file per dataset
├── docs/                 method, results, failure analysis, model card, dataset guides
├── notebooks/            Kaggle training notebook
├── scripts/              notebook generator
├── src/tumorseg/
│   ├── data/             download, dataset layouts, splits, NIfTI I/O, preprocessing, augmentation, synthetic scans
│   ├── models/           residual U-Net and losses
│   ├── engine/           training, prediction, evaluation, fine-tuning with cross-testing
│   ├── app.py            Gradio web app
│   ├── cli.py            command line
│   ├── config.py         config loading and automatic planning
│   ├── metrics.py        Dice, HD95, sensitivity, precision, confidence intervals
│   ├── report.py         results tables and model comparison
│   └── visualisation.py  overlay pictures
└── tests/
```

## Limitations

- Every BraTS patient has a tumour, so the model cannot say whether a person has one.
- The main model was built for untreated adult glioma. Scans after treatment and other tumours need further training.
- Inputs must match BraTS preprocessing: four aligned sequences, skull removed, 1 mm voxels.
- Scores drop on scans from other hospitals, and some patients fail completely. See the outside tests above.

More in the [model card](docs/model_card.md).

## Development

```bash
make test    # run the tests
make lint    # check style
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Outside test data: UTSW-Glioma, Reddy et al. (2026), [doi:10.7937/dfae-1b86](https://doi.org/10.7937/dfae-1b86);
MU-Glioma-Post, [doi:10.7937/7k9k-3c83](https://doi.org/10.7937/7k9k-3c83); both CC BY 4.0. BraTS-Africa, Adewole et al. (2024), The Cancer Imaging Archive,
[doi:10.7937/v8h6-8x67](https://doi.org/10.7937/v8h6-8x67), CC BY 4.0.

Data: BraTS 2021 ([Baid et al., 2021](https://arxiv.org/abs/2107.02314)), via
[Kaggle](https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1). Please cite the BraTS papers if you use it.
The design follows ideas from nnU-Net ([Isensee et al.](https://arxiv.org/abs/1904.08128)).

Code is released under the [MIT License](LICENSE). The dataset has its own terms and is not included.
