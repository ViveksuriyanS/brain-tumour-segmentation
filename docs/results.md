# Results by dataset

Each table is a separate test on different patients. Do not read a change between tables as progress from
one year to the next: the tumour types, hospitals and difficulty differ too.

**Correction, December 2026:** a code review found that scans smaller than the model's input block were given a different
border in testing than in training. It affected 53 of the 474 test scans. The scores below were recalculated for those
scans with the same trained models. Averages moved by less than 0.02.

## BraTS 2021: adult glioma, before treatment (25 test scans)

| Region | Dice | 95% range | Worst case | HD95 (mm) |
|---|---|---|---|---|
| WT | 0.920 | 0.891–0.945 | 0.693 | 6.8 |
| TC | 0.915 | 0.851–0.963 | 0.381 | 4.1 |
| ET | 0.873 | 0.812–0.921 | 0.342 | 3.8 |

## BraTS-Africa (2023): glioma, outside test (95 test scans)

| Region | Dice | 95% range | Worst case | HD95 (mm) |
|---|---|---|---|---|
| WT | 0.898 | 0.871–0.920 | 0.019 | 11.2 |
| TC | 0.761 | 0.704–0.812 | 0.000 | 20.2 |
| ET | 0.744 | 0.698–0.787 | 0.000 | 20.2 |

## BraTS-Africa (2023): other brain tumours, outside test (51 test scans)

| Region | Dice | 95% range | Worst case | HD95 (mm) |
|---|---|---|---|---|
| WT | 0.819 | 0.769–0.860 | 0.167 | 23.0 |
| TC | 0.768 | 0.711–0.823 | 0.076 | 19.2 |
| ET | 0.792 | 0.740–0.840 | 0.312 | 12.5 |

### What the outside test shows

The model was trained on 200 BraTS 2021 patients and was **not** retrained for these scans from Nigeria.

- **The whole tumour holds up best** in glioma: 0.898, against 0.920 on BraTS 2021.
- **The core and enhancing tumour drop clearly**: enhancing tumour falls from 0.873 to 0.744.
- **The model misses enhancing tumour more than it invents it.** In glioma, precision is 0.936 but
  sensitivity is 0.655, so it finds about two thirds of the enhancing area.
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
| WT | 0.898 | 0.924 | 0.900–0.940 | +0.026 (0.015 to 0.038) | 9.0 |
| TC | 0.761 | 0.857 | 0.813–0.896 | +0.096 (0.063 to 0.132) | 11.4 |
| ET | 0.744 | 0.853 | 0.814–0.885 | +0.109 (0.086 to 0.134) | 9.5 |

## BraTS-Africa (2023): other brain tumours, after fine-tuning (51 test scans)

| Region | Dice before | Dice after | 95% range after | Change (95% range) | HD95 after (mm) |
|---|---|---|---|---|---|
| WT | 0.819 | 0.866 | 0.816–0.903 | +0.048 (0.025 to 0.072) | 14.1 |
| TC | 0.768 | 0.851 | 0.794–0.896 | +0.082 (0.033 to 0.127) | 10.5 |
| ET | 0.792 | 0.852 | 0.798–0.896 | +0.060 (0.003 to 0.101) | 15.7 |

### What fine-tuning changed

The BraTS 2021 model was trained for 2,000 more steps on African scans. This was done five times, each time leaving out a
different fifth of the patients, so **every patient was scored by a model that never saw them**.

- **All three regions improved in both groups**, most of all the core and enhancing tumour in glioma.
- **Fewer serious failures:** patients with any region below 0.5 fell from 23 to 10 of 146. Some still score zero.
- **Little was forgotten:** the first of the five models scored 0.913 / 0.921 / 0.870 (WT / TC / ET) on the 25 BraTS 2021
  test patients, against 0.920 / 0.915 / 0.873 before. The averages barely moved, but 18 to 20 of the 25 patients scored
  slightly lower in each region.

## UTSW-Glioma: adult glioma before treatment, outside test (241 test scans)

| Region | Dice, all patients | 95% range | Patients who have the region | Dice, those patients | 95% range | Median |
|---|---|---|---|---|---|---|
| WT | 0.910 | 0.894–0.925 | 241 | 0.910 | 0.894–0.925 | 0.952 |
| TC | 0.672 | 0.622–0.724 | 213 | 0.723 | 0.676–0.771 | 0.935 |
| ET | 0.728 | 0.682–0.773 | 180 | 0.859 | 0.828–0.885 | 0.930 |

### How to read this table

The BraTS 2021 model was **not** retrained for these scans from a hospital in Texas.

- **Whole tumour transfers well:** 0.910, against 0.920 on BraTS 2021.
- **Many patients here have no enhancing tumour** (61 of 241) or no core (28). Dice is then 1 if the model marks nothing
  and 0 if it marks even a speck. It left the enhancing region empty in only 21 of those 61, though most false marks were
  small (half were under 0.15 ml). This is why both averages are shown.
- **The core is the weak point:** it is usually very good (median 0.935) but falls below 0.5 in 48 of 213 patients. The
  cause has not been studied.
- **121 patients were left out.** 362 patients have hand-corrected outlines, but 121 use label numbers that the archive
  page does not define. That rule was set before the scores were known. These patients may differ from the ones kept.

## MU-Glioma-Post: adult glioma after treatment (62 test scans from 20 patients)

This dataset uses the BraTS 2024 labels, but it is **not** the official BraTS 2024 dataset.

| Region | Dice before | Dice after | 95% range after | Change (95% range) | HD95 after (mm) |
|---|---|---|---|---|---|
| WT | 0.681 | 0.833 | 0.733–0.914 | +0.152 (0.109 to 0.203) | 16.1 |
| TC | 0.526 | 0.720 | 0.615–0.823 | +0.194 (0.085 to 0.301) | 45.8 |
| ET | 0.633 | 0.730 | 0.621–0.832 | +0.097 (−0.004 to 0.184) | 45.3 |
| RC (surgical cavity) | not predicted | 0.636 | 0.517–0.742 | – | 53.1 |

### What training on after-treatment scans changed

"Before" is the BraTS 2021 model. "After" is the same model trained for 10,000 more steps on 464 scans from 163 other
patients, with the surgical cavity added as a new region.

- **Scans after treatment are much harder** for a model that only saw untreated tumours: whole tumour falls to 0.681.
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
