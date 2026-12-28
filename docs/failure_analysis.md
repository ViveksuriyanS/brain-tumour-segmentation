# Why the model fails on some patients

The BraTS 2021 model was tested on 146 BraTS-Africa patients without retraining. In **23 of them**, at least one region
scored a Dice below 0.5. Each patient below is counted once, by its main problem. Rules were applied to the volumes in
`per_case.csv`, and eight patients were also checked by eye.

| Main problem | Patients | How it was decided |
|---|---|---|
| Too much tumour core | 13 | Predicted core much larger than the reference (at least 1.6 times) |
| Enhancing tumour or core missed | 7 | Less than half of the reference volume found |
| Very small tumour | 2 | Whole tumour under 5 ml, so a few voxels decide the score |
| Whole tumour missed | 1 | 4 ml found out of 40 ml |

## What the pictures show

- **Core against swelling.** In several patients the model finds the right tumour but labels part of it as non-enhancing
  core, where the reference calls all of it swelling. The whole-tumour score can stay above 0.9 while the core score
  falls below 0.2. Annotators may draw this boundary differently, so not every case is clearly a model error.
- **Fluid mistaken for tumour.** In patient 00110, enlarged ventricles (normal fluid spaces) were marked as core.
- **Unusual tumours.** Patient 00153 has a very large, bright mass and patient 00229 has a dark one on FLAIR. Most of
  each was missed. Neither looks like a typical BraTS 2021 glioma.
- **Small tumours.** Patients 00215 and 00227 have tumours of 1.0 and 3.9 ml, and the model found none of their cores.
- **One failure was our own bug.** Patient 00129 first scored below 0.5 because small scans were given a wrong border in
  testing. With that corrected, the same model scores 0.90 for the whole tumour.

## What to do about it

1. **Adapt the model** using some of these patients. This has now been done: patients with a region below 0.5 fell from 23
   to **10 of 146**. See [results.md](results.md).
2. **Report small tumours separately**, because Dice is harsh on them.
3. **Ask a radiologist** to review the core and swelling cases before treating them all as errors.

The eight pictures were chosen because they failed, so they do not show typical performance.
