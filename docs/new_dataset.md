# Train on another cancer

Suitable data is 3D CT or MRI with expert outlines. Photos, microscope slides and blood tests need a different model.

## 1. Arrange the files
```text
Task03_Liver/
├── dataset.json
├── imagesTr/   liver_001.nii.gz ...
└── labelsTr/   liver_001.nii.gz ...
```
`dataset.json` lists the modality, label names and training pairs. Decathlon downloads already look like this.

## 2. Create the config
```bash
tumorseg auto --data data/Task03_Liver --out configs/liver.yaml
```

## 3. Check it before training
- **`normalise`**: `ct` for CT, `zscore` for MRI.
- **`regions`**: each region lists its label values. For organ-plus-tumour data, the organ includes the tumour.
- **`group_regex`**: needed when a patient has several scans. For names like `p012_scan1`, use `(p\d+)_`.
- **`batch`** and **`patch`**: reduce these if the GPU runs out of memory.

## 4. Train and test
```bash
tumorseg run --config configs/liver.yaml --data data/Task03_Liver --work work/liver --out runs/liver
```
Use a new `--work` folder whenever the cases or config change.
