# Which other datasets fit this project

Reviewed on 27 December 2026 from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/dataset-explorer/)
(TCIA). A dataset fits if it has the four MRI types the model needs, and tumour outlines using the BraTS regions.

| Dataset | Patients | What it adds | Status |
|---|---|---|---|
| [BraTS-Africa](https://doi.org/10.7937/v8h6-8x67) | 146 | Outside test: scans from Nigeria | Tested, see [results](results.md) |
| [MU-Glioma-Post](https://doi.org/10.7937/7k9k-3c83) | 203 | Glioma after treatment, with the surgical cavity | Trained and tested, see [results](results.md) |
| [UTSW-Glioma](https://doi.org/10.7937/dfae-1b86) | 625 (362 hand-corrected) | Outside test: glioma before treatment, another hospital | Tested on 241, see [results](results.md) |
| [UCSD-PTGBM](https://doi.org/10.7937/fwv2-dt74) | 178 | Glioma after treatment, a second hospital | Not supported yet |
| [UCSD-BMETS-Longitudinal](https://doi.org/10.7937/5ejb-9g94) | 300 | Cancer that spread to the brain | Not supported yet, 163 GB |
| [BraTS-PEDs](https://doi.org/10.7937/dx5c-tj86) | 457 | Children's glioma | Needs its own model |

## Not suitable
- **UCSF-PDGM:** part of BraTS 2021, so it is not a fair outside test for this model.
- **Meningioma-SEG-CLASS:** has no T2 scan, and the images need a controlled-access request.

## Points to remember
- MU-Glioma-Post outlines were drafted by an nnU-Net model, then checked and refined by neuroradiologists.
- MU-Glioma-Post is not the official BraTS 2024 set. It uses the same four labels.
- No copies of the 250 BraTS 2021 scans used here were found in either set. The closest matches (0.935 and 0.941) look like
  different patients: two different BraTS 2021 patients reach 0.932, and the same scan would be near 1.
- About a third of the hand-corrected UTSW-Glioma masks contain labels 3 or 5, which the archive page does not
  explain. `tumorseg arrange` leaves those patients out rather than guess what the labels mean.

## Use one
```bash
tumorseg arrange --kind utsw-glioma --data downloads/UTSW-Glioma --out data/utsw
tumorseg external --config configs/utsw_glioma.yaml --data data/utsw --ckpt runs/brats/best.pt --out runs/utsw

tumorseg arrange --kind mu-glioma-post --data downloads/MU-Glioma-Post --out data/mu
tumorseg run --config configs/mu_glioma_post.yaml --data data/mu --work work/mu --out runs/mu --init runs/brats/best.pt
```
