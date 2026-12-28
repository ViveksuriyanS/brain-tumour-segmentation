# Model card

**Status:** main model trained and tested on a 250-patient subset; adapted versions tested on two more datasets. The trained weights are not released.

| | |
|---|---|
| Task | Outline brain tumour regions in 3D MRI |
| Input | T1, contrast-enhanced T1, T2 and FLAIR; aligned, skull removed, 1 mm voxels |
| Output | Mask of swelling, non-enhancing or dead core, and enhancing tumour |
| Data | BraTS 2021, adult glioma: 250 of 1,251 labelled patients (200 training, 25 validation, 25 test) |

## Intended use
Research, teaching and method comparison.

## Not intended for
- Diagnosis, treatment planning or any clinical decision.
- Deciding whether a person has a tumour. The training data has no healthy scans.
- Children's tumours, metastases or meningioma. Scans taken after surgery need the adapted version, for research only.

## Risks
- **Different hospitals:** scores dropped on scans from Nigeria and Texas, and a few patients failed completely (see below).
- **Uneven performance:** averages hide failures. Check the worst cases in `per_case.csv`, especially small tumours.
- **Fairness:** performance has not been checked by age, sex or ethnicity.

## Results
Scored once on 25 held-out patients that were not used for training or for choosing the model.

| | WT | TC | ET |
|---|---|---|---|
| Dice | 0.920 | 0.915 | 0.873 |
| 95% confidence interval | 0.891–0.945 | 0.851–0.963 | 0.812–0.921 |
| Worst patient, Dice | 0.693 | 0.381 | 0.342 |
| HD95 (mm) | 6.8 | 4.1 | 3.8 |

The test set is small and comes from the same collection as the training data, so expect different scores elsewhere.

### Outside test
No retraining. Mean Dice:

| | WT | TC | ET |
|---|---|---|---|
| BraTS-Africa, glioma (95) | 0.898 | 0.761 | 0.744 |
| BraTS-Africa, other brain tumours (51) | 0.819 | 0.768 | 0.792 |
| UTSW-Glioma (241) | 0.910 | 0.672 | 0.728 |
| UTSW-Glioma, only patients who have the region | 0.910 | 0.723 | 0.859 |
| MU-Glioma-Post, after treatment (62 scans, 20 patients) | 0.681 | 0.526 | 0.633 |

On the African scans the model tends to miss enhancing tumour rather than invent it. On UTSW-Glioma it often adds a small false
mark where there is none.

### Adapted versions
Mean Dice on patients the adapted model never saw:

| | WT | TC | ET | Surgical cavity |
|---|---|---|---|---|
| BraTS-Africa, glioma (95) | 0.924 | 0.857 | 0.853 | – |
| BraTS-Africa, other brain tumours (51) | 0.866 | 0.851 | 0.852 | – |
| MU-Glioma-Post, after treatment (62 scans, 20 patients) | 0.833 | 0.720 | 0.730 | 0.636 |

Details are in [results.md](results.md).
