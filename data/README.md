# Data

The full dataset is not stored in this repository because of its size. It is the public **PanSegData** release (https://osf.io/kysnj/), licensed **CC BY-NC 4.0**.
Download it with `python scripts/data/download_pansegdata.py --out data/pansegdata --what license meta t1` (see the main README, Section 10).

## `sample/`

Two cases from the public release, redistributed under the dataset's CC BY-NC 4.0 licence (attribution required, non-commercial use only):

| File | Content | Cohort |
|---|---|---|
| `MCF_0034_0000.nii.gz`, `MCF_0034_label.nii.gz` | T1 image and expert pancreas label | Centre 2 (MCF), internal validation case |
| `NWU_0004_0000.nii.gz`, `NWU_0004_label.nii.gz` | T1 image and expert pancreas label | Centre 3 (NWU), external test case |

Labels are binary (1 = pancreas, 0 = background). File names follow nnU-Net conventions (`_0000` marks the image channel). These two cases are the ones shown in the qualitative figures (`docs/figures/`).

## Required citation

Zhang, Z., Keles, E., Durak, G., et al., Bagci, U. (2025). Large-scale multi-center CT and MRI segmentation of pancreas with deep learning. *Medical Image Analysis*, 99, 103382. https://doi.org/10.1016/j.media.2024.103382
