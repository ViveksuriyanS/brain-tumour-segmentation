# Model card

**Status:** no trained weights are released yet. Complete the results section after training.

| | |
|---|---|
| Task | Outline brain tumour regions in 3D MRI |
| Input | T1, contrast-enhanced T1, T2 and FLAIR; aligned, skull removed, 1 mm voxels |
| Output | Mask of swelling, non-enhancing or dead core, and enhancing tumour |
| Training data | BraTS 2021, adult glioma, 1,251 labelled patients |

## Intended use
Research, teaching and method comparison.

## Not intended for
- Diagnosis, treatment planning or any clinical decision.
- Deciding whether a person has a tumour. The training data has no healthy scans.
- Children's tumours, metastases, meningioma, or scans taken after surgery.

## Risks
- **Different hospitals:** scores may drop on scanners and protocols not seen in training.
- **Uneven performance:** averages hide failures. Check the worst cases in `per_case.csv`, especially small tumours.
- **Fairness:** performance has not been checked by age, sex or ethnicity.

## Results
*To be added from `summary.csv`: Dice with confidence interval, HD95 and worst case for each region.*
