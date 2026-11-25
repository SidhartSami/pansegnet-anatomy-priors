# PaNSegNet (upstream code, unmodified excerpt)

This folder contains the files of the original PanSegNet implementation that define the model and its trainer, copied unmodified under the Apache License 2.0 (see `LICENSE`).
It is provided for reference and to make the repository self-contained; it is not our work.

- Upstream repository: https://github.com/NUBagciLab/PaNSegNet (commit `384b65a`)
- Paper: Zhang et al., "Large-Scale Multi-Center CT and MRI Segmentation of Pancreas with Deep Learning", Medical Image Analysis, 2025 (arXiv:2405.12367). A copy of the paper is in `docs/paper/`.
- Underlying framework: nnU-Net v1 (https://github.com/MIC-DKFZ/nnUNet/tree/nnunetv1). The full PanSegNet source tree (a modified nnU-Net v1.7.0) must be installed to run these files: clone the upstream repository and `pip install -e src`.

Files included:

| File | Role |
|---|---|
| `nnunet/network_architecture/generic_TransUNet.py` | U-Net with the attention block inserted at the bottleneck |
| `nnunet/network_architecture/trans_block.py`, `custom_modules/` | Linear-attention transformer layers and positional embedding |
| `nnunet/training/network_training/nnTransUNetTrainerV2.py` | nnU-Net trainer that builds and trains the network |
| `inference_t1.sh`, `inference_t2.sh` | Upstream inference scripts for multi-centre prediction |

What we implemented on top of this code (our own work) lives in `scripts/` and `scripts/nnunet_extensions/`.
