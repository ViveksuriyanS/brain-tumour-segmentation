# Which other datasets fit this project

Reviewed on 27 December 2026 from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/dataset-explorer/)
(TCIA). A dataset fits if it has the four MRI types the model needs, and tumour outlines using the BraTS regions.

| Dataset | Patients | What it adds | Status |
|---|---|---|---|
| [BraTS-Africa](https://doi.org/10.7937/v8h6-8x67) | 146 | Outside test: scans from Nigeria | Tested, see [results](results.md) |
| [MU-Glioma-Post](https://doi.org/10.7937/7k9k-3c83) | 203 | Glioma after treatment, with the surgical cavity | Supported, not yet run |
| [UTSW-Glioma](https://doi.org/10.7937/dfae-1b86) | 625 (362 hand-corrected) | Outside test: glioma before treatment, another hospital | Supported, not yet run |
| [UCSD-PTGBM](https://doi.org/10.7937/fwv2-dt74) | 178 | Glioma after treatment, a second hospital | Not supported yet |
| [UCSD-BMETS-Longitudinal](https://doi.org/10.7937/5ejb-9g94) | 300 | Cancer that spread to the brain | Not supported yet, 163 GB |
| [BraTS-PEDs](https://doi.org/10.7937/dx5c-tj86) | 457 | Children's glioma | Needs its own model |

## Not suitable
- **UCSF-PDGM:** part of BraTS 2021, so it is not a fair outside test for this model.
- **Meningioma-SEG-CLASS:** has no T2 scan, and the images need a controlled-access request.

## Points to remember
- MU-Glioma-Post outlines were drafted by an nnU-Net model, then checked and refined by neuroradiologists.
- MU-Glioma-Post is not the official BraTS 2024 set. It uses the same four labels.
- No overlap between these sets and BraTS 2021 is documented on their TCIA pages, but it has not been ruled out scan by scan.

## Use one
```bash
tumorseg arrange --kind utsw-glioma --data downloads/UTSW-Glioma --out data/utsw
tumorseg external --config configs/utsw_glioma.yaml --data data/utsw --ckpt runs/brats/best.pt --out runs/utsw

tumorseg arrange --kind mu-glioma-post --data downloads/MU-Glioma-Post --out data/mu
tumorseg run --config configs/mu_glioma_post.yaml --data data/mu --work work/mu --out runs/mu --init runs/brats/best.pt
```
