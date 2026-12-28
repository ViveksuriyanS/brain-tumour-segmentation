# Results by dataset

Each table is a separate test on different patients. Do not read a change between tables as progress from
one year to the next: the tumour types, hospitals and difficulty differ too.

## BraTS 2021: adult glioma, before treatment (25 test scans)

| Region | Dice | 95% range | Worst case | HD95 (mm) |
|---|---|---|---|---|
| WT | 0.918 | 0.887–0.944 | 0.693 | 7.8 |
| TC | 0.914 | 0.851–0.963 | 0.381 | 4.1 |
| ET | 0.872 | 0.812–0.920 | 0.342 | 3.8 |

## BraTS-Africa (2023): glioma, outside test (95 test scans)

| Region | Dice | 95% range | Worst case | HD95 (mm) |
|---|---|---|---|---|
| WT | 0.886 | 0.856–0.913 | 0.007 | 11.2 |
| TC | 0.745 | 0.687–0.798 | 0.000 | 20.6 |
| ET | 0.735 | 0.688–0.777 | 0.000 | 20.4 |

## BraTS-Africa (2023): other brain tumours, outside test (51 test scans)

| Region | Dice | 95% range | Worst case | HD95 (mm) |
|---|---|---|---|---|
| WT | 0.815 | 0.766–0.857 | 0.199 | 23.1 |
| TC | 0.765 | 0.707–0.820 | 0.076 | 19.3 |
| ET | 0.789 | 0.738–0.836 | 0.312 | 12.0 |

### What the outside test shows

The model was trained on 200 BraTS 2021 patients and was **not** retrained for these scans from Nigeria.

- **The whole tumour holds up best** in glioma: 0.886, against 0.918 on BraTS 2021.
- **The core and enhancing tumour drop clearly**: enhancing tumour falls from 0.872 to 0.735.
- **The model misses tumour more than it invents it.** For enhancing tumour in glioma, precision is 0.932 but
  sensitivity is 0.649, so it finds about two thirds of the enhancing area.
- **Some patients fail completely**, with a Dice score at or near zero.
- The second group contains tumour types the model never saw in training.

The BraTS-Africa scans came from 1.5T scanners, often with thick slices, which may explain part of the drop. This test
does not separate that from other differences between the two datasets.

Data: Adewole et al. (2024), BraTS-Africa, The Cancer Imaging Archive,
[doi:10.7937/v8h6-8x67](https://doi.org/10.7937/v8h6-8x67), CC BY 4.0. The scans were read from a Kaggle copy with the
same number of patients and files.

## BraTS-Africa (2023): glioma, after fine-tuning (95 test scans)

| Region | Dice before | Dice after | 95% range after | Change (95% range) | HD95 after (mm) |
|---|---|---|---|---|---|
| WT | 0.886 | 0.910 | 0.879–0.935 | +0.024 (0.009 to 0.039) | 9.8 |
| TC | 0.745 | 0.845 | 0.796–0.887 | +0.100 (0.067 to 0.137) | 18.2 |
| ET | 0.735 | 0.841 | 0.797–0.877 | +0.106 (0.083 to 0.131) | 16.5 |

## BraTS-Africa (2023): other brain tumours, after fine-tuning (51 test scans)

| Region | Dice before | Dice after | 95% range after | Change (95% range) | HD95 after (mm) |
|---|---|---|---|---|---|
| WT | 0.815 | 0.868 | 0.825–0.904 | +0.054 (0.031 to 0.080) | 13.9 |
| TC | 0.765 | 0.853 | 0.795–0.899 | +0.087 (0.037 to 0.132) | 10.4 |
| ET | 0.789 | 0.853 | 0.801–0.898 | +0.064 (0.008 to 0.108) | 15.7 |

### What fine-tuning changed

The BraTS 2021 model was trained for 2,000 more steps on African scans. This was done five times, each time leaving out a
different fifth of the patients, so **every patient was scored by a model that never saw them**.

- **All three regions improved in both groups**, most of all the core and enhancing tumour in glioma.
- **Fewer serious failures:** patients with any region below 0.5 fell from 24 to 11 of 146. Some still score zero.
- **Little was forgotten:** the first of the five models scored 0.913 / 0.921 / 0.870 (WT / TC / ET) on the 25 BraTS 2021
  test patients, against 0.918 / 0.914 / 0.872 before. The averages barely moved, but 18 to 20 of the 25 patients scored
  slightly lower in each region.

## UTSW-Glioma: adult glioma before treatment, outside test (241 test scans)

| Region | Dice, all patients | 95% range | Patients who have the region | Dice, those patients | 95% range | Median |
|---|---|---|---|---|---|---|
| WT | 0.911 | 0.895–0.925 | 241 | 0.911 | 0.895–0.925 | 0.952 |
| TC | 0.670 | 0.619–0.720 | 213 | 0.716 | 0.664–0.764 | 0.935 |
| ET | 0.726 | 0.681–0.771 | 180 | 0.850 | 0.819–0.878 | 0.929 |

### How to read this table

The BraTS 2021 model was **not** retrained for these scans from a hospital in Texas.

- **Whole tumour transfers well:** 0.911, against 0.918 on BraTS 2021.
- **Many patients here have no enhancing tumour** (61 of 241) or no core (28). Dice is then 1 if the model marks nothing
  and 0 if it marks even a speck. It left the enhancing region empty in only 22 of those 61, though the false marks were
  tiny (typically 0.02 ml). This is why both averages are shown.
- **The core is the weak point:** it is usually very good (median 0.935) but falls below 0.5 in 50 of 213 patients. The
  cause has not been studied.
- **121 patients were left out.** 362 patients have hand-corrected outlines, but 121 use label numbers that the archive
  page does not define. That rule was set before the scores were known. These patients may differ from the ones kept.

## MU-Glioma-Post: adult glioma after treatment (62 test scans from 20 patients)

This dataset uses the BraTS 2024 labels, but it is **not** the official BraTS 2024 dataset.

| Region | Dice before | Dice after | 95% range after | Change (95% range) | HD95 after (mm) |
|---|---|---|---|---|---|
| WT | 0.684 | 0.831 | 0.729–0.909 | +0.146 (0.107 to 0.189) | 16.2 |
| TC | 0.526 | 0.720 | 0.609–0.821 | +0.194 (0.082 to 0.301) | 45.8 |
| ET | 0.633 | 0.730 | 0.614–0.832 | +0.097 (−0.005 to 0.186) | 45.3 |
| RC (surgical cavity) | not predicted | 0.652 | 0.533–0.759 | – | 47.1 |

### What training on after-treatment scans changed

"Before" is the BraTS 2021 model. "After" is the same model trained for 10,000 more steps on 464 scans from 163 other
patients, with the surgical cavity added as a new region.

- **Scans after treatment are much harder** for a model that only saw untreated tumours: whole tumour falls to 0.684.
- **More training helps clearly** for the whole tumour and core. For enhancing tumour the average gain could still be zero.
- **It now marks enhancing tumour too readily:** where there is none (8 scans), it left the region empty in 3, down from 6.
  Where there is some (54 scans), Dice rose from 0.615 to 0.782.
- **Only 20 patients were tested**, so the ranges are wide. They were calculated by patient, because scans of the same
  person are alike.
- The reference outlines were drafted by a similar type of model and then corrected by neuroradiologists, which may favour
  models like this one.

Data: MU-Glioma-Post, [doi:10.7937/7k9k-3c83](https://doi.org/10.7937/7k9k-3c83), and Reddy et al. (2026), UTSW-Glioma,
[doi:10.7937/dfae-1b86](https://doi.org/10.7937/dfae-1b86). Both from The Cancer Imaging Archive, CC BY 4.0, read from
Kaggle copies.
