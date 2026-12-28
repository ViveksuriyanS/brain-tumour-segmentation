# Method

## Data
Patients are split 80/10/10 into training, validation and test sets with a fixed seed. Set `group_regex` when a patient
has several scans, so they stay together. Test scans are never added to the training cache.

Each scan is turned to a standard orientation, cropped to the brain and normalised per sequence, using brain voxels
only. CT datasets are instead clipped and scaled using labelled tissue from the training patients.

## Model
A 3D residual U-Net takes 128³-voxel patches with four channels. It halves the resolution five times and grows from 32
to 320 channels (31.8 million parameters). When voxels are not cubes, the thick axis is halved later than the others.

| Choice | Reason |
|---|---|
| Three overlapping outputs (WT, TC, ET) | These are the regions being scored, and they are nested |
| Dice + cross-entropy | Dice handles rare tumour voxels; cross-entropy gives steady gradients |
| Deep supervision at three scales | Trains deeper layers directly |
| Half of patches centred on tumour | Random patches would mostly show healthy tissue |
| Instance normalisation | Works with a batch size of two |

## Training
AdamW with a polynomial learning-rate decay, gradient clipping and mixed precision. Augmentation covers rotation, zoom,
flips, brightness, contrast and noise. Rotations are done in millimetres, so tissue is not distorted when voxels are not
cubes. The checkpoint with the best mean Dice on up to 16 validation scans (`val_cases`) is kept. A run with the
same seed draws the same patches, and a resumed run continues where it stopped.

## Prediction
Overlapping windows are blended with more weight at their centres and averaged over eight flips. The result is mapped
back to the original scan geometry.

## Evaluation
Scores are computed on original-resolution scans: Dice, 95% Hausdorff distance (HD95), sensitivity, precision and
volume. When a region is missed or invented entirely, the BraTS penalties apply: Dice 0 and HD95 373.13 mm.
Confidence intervals come from resampling patients 2,000 times, so several scans of one person count once.

When a patient does not have a region, Dice is 1 if the model marks nothing and 0 if it marks anything. The summary
therefore also gives the average over scans that have the region.

## Safeguards
The code stops with an explanation when test scans were used in training, when a folder holds results from another split
or other settings (only the number of steps may change), when a label does not line up with its scan, or when it
contains unknown values.

## Ideas to explore
- Compare against nnU-Net on the same split.
- Remove one design choice at a time to measure what it adds.
- Find out why the tumour core fails for some UTSW-Glioma patients.
- Check whether the model's confidence matches how often it is right.
