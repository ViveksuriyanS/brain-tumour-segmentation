# Model card

**Status:** trained and tested on a 250-patient subset. The trained weights are not released.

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
- Children's tumours, metastases, meningioma, or scans taken after surgery.

## Risks
- **Different hospitals:** scores dropped on scans from Nigeria, and a few patients failed completely (see below).
- **Uneven performance:** averages hide failures. Check the worst cases in `per_case.csv`, especially small tumours.
- **Fairness:** performance has not been checked by age, sex or ethnicity.

## Results
Scored once on 25 held-out patients that were not used for training or for choosing the model.

| | WT | TC | ET |
|---|---|---|---|
| Dice | 0.918 | 0.914 | 0.872 |
| 95% confidence interval | 0.887–0.944 | 0.851–0.963 | 0.812–0.920 |
| Worst patient, Dice | 0.693 | 0.381 | 0.342 |
| HD95 (mm) | 7.8 | 4.1 | 3.8 |

The test set is small and comes from the same collection as the training data, so expect different scores elsewhere.

### Outside test
BraTS-Africa, 146 patients, no retraining. Mean Dice:

| | WT | TC | ET |
|---|---|---|---|
| Glioma (95) | 0.886 | 0.745 | 0.735 |
| Other brain tumours (51) | 0.815 | 0.765 | 0.789 |

The model tends to miss enhancing tumour rather than invent it. Details are in [results.md](results.md).
