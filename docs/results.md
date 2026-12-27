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
