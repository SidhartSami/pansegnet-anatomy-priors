<div align="center">

# Reproducing and Extending PanSegNet for Pancreas Segmentation on T1-Weighted MRI

### Anatomical priors, synthetic data, appearance randomisation, ensembling and self-training under a controlled, pre-specified protocol

![Status](https://img.shields.io/badge/status-private%20research%20repository-444444?style=flat-square&logo=github&logoColor=white)
![Task](https://img.shields.io/badge/task-pancreas%20segmentation-0072B2?style=flat-square)
![Modality](https://img.shields.io/badge/modality-T1%20MRI-0072B2?style=flat-square)
![Framework](https://img.shields.io/badge/framework-nnU--Net%20v1.7.0-009E73?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Protocol](https://img.shields.io/badge/protocol-pre--specified%20decision%20rules-E69F00?style=flat-square)

[Course report (PDF)](report/report.pdf) &nbsp;|&nbsp; [Preprint draft (PDF)](preprint/manuscript.pdf) &nbsp;|&nbsp; [Abstract](#abstract) &nbsp;|&nbsp; [Results](#4-results) &nbsp;|&nbsp; [Qualitative](#5-qualitative-results) &nbsp;|&nbsp; [Checkpoints](#7-released-checkpoints) &nbsp;|&nbsp; [Reproducibility](#8-reproducing-the-experiments) &nbsp;|&nbsp; [Data](#10-data-availability-and-responsible-use) &nbsp;|&nbsp; [Citation](#11-citation)

</div>

---

## Abstract

Automatic pancreas segmentation on MRI is clinically useful and technically difficult: the organ is small, irregular and low in contrast, and expert annotations disagree. PanSegNet (Zhang et al., 2025) reports a Dice score
of 85.0 on T1-weighted MRI. We reproduce this result on a centre-based split (Dice 0.8505 on 63 held-out cases) and show that the same model reaches only 0.788 on 72 cases from three unseen centres, a gap of about six points that the original paper also reports (its Table 4) and that remains open. We then test five modifications under rules fixed before each run: auxiliary supervision from neighbouring-organ pseudo-labels, synthetic training images, appearance randomisation, test-time intensity
correction, and model combination, plus a self-training variant. A plain nnU-Net matches the attention-augmented PanSegNet in our single-fold reproduction. Of the modifications, only combining independently trained models yields a consistent gain: a six-model
ensemble improves mean Dice from 0.8505 to 0.8587 internally and from 0.7878 to 0.7952 externally (10%-trimmed paired difference +0.40 and +0.44 points, both p &lt; 0.001), with lower boundary error and higher precision and recall.
The gain saturates at three to four models, and a single self-trained network reaches the same external score as the ensemble. Fine-tuning with 48 labelled external-centre cases, in three-fold cross-validation, is the only single change that meets the pre-set threshold
(external +0.88 points, p &lt; 0.001, mean 0.7964; internal unchanged; recall slightly lower), and a learning curve shows that performance is still rising with the amount of training data. The remaining modifications do not exceed run-to-run noise (about 0.14 points, measured with a seed repeat).
All negative results are reported together with the protocol, statistics and limitations.

**Task scope.** The target is the pancreas as an organ (binary pancreas versus background). The data contain no tumour labels.

![Study overview of the T1 MRI cohorts, experiments, and evaluation protocols](docs/figures/study-overview.png)

---

## Contents

1. [Introduction](#1-introduction)
2. [Study design and protocol](#2-study-design-and-protocol)
3. [Baseline reproduction](#3-baseline-reproduction)
4. [Results](#4-results)
5. [Qualitative results](#5-qualitative-results)
6. [Discussion and limitations](#6-discussion-and-limitations)
7. [Released checkpoints](#7-released-checkpoints)
8. [Reproducing the experiments](#8-reproducing-the-experiments)
9. [Repository layout](#9-repository-layout)
10. [Data availability and responsible use](#10-data-availability-and-responsible-use)
11. [Data](#10-data-availability-and-responsible-use) &nbsp;|&nbsp; [Citation](#11-citation)
12. [Roadmap and status](#12-roadmap-and-status)

---

## 1. Introduction

PanSegNet extends nnU-Net, a self-configuring 3D U-Net recipe, with a single linear-attention block at the network bottleneck (about 44 M parameters against 31 M for plain nnU-Net).
The authors train on two centres and evaluate internally with five-fold cross-validation and externally on three further centres.

Two observations motivated this study. First, the practically relevant weakness is cross-centre generalisation, not internal accuracy, which is close to the ceiling set by inter-observer disagreement
(kappa about 0.62 to 0.64 in the original paper). Second, the benefit of the attention block over plain nnU-Net, and run-to-run variability, were not quantified in a way we could reproduce.
We therefore ask: (i) does the published result reproduce, including on unseen centres; (ii) do well-motivated modifications improve it beyond measured noise; (iii) what does this imply for the architecture's contribution.

## 2. Study design and protocol

| Item | Specification |
|---|---|
| Data | 313 labelled T1 cases from centres 1-2 (NYU, MCF) for training and validation; 72 labelled cases from centres 3-5 (NWU 30, AHN 17, MCA 25) as external test |
| Split | One of five folds (fold 0): 250 training, 63 validation. The same 63 cases for every model |
| Network | PanSegNet (nnU-Net v1.7.0 fork), 3D full resolution, patch 32 x 224 x 224, batch 2, 600 epochs, SGD lr 0.01 |
| Inference | Mirror test-time augmentation, final-epoch checkpoint, no post-processing |
| Metrics | Dice, 95th-percentile Hausdorff distance (HD95), average symmetric surface distance (ASSD), precision, recall |
| Statistics | 10%-trimmed mean of paired Dice differences, percentile bootstrap (interval), sign-flip test; Wilcoxon test for the median |
| Decision rule | An idea is an improvement only if the external trimmed gain is at least +0.5 Dice points with an interval excluding 0, internal Dice is not lower by more than 0.5, and HD95 and ASSD are not worse |
| External data | Used for final reporting only and never to select a model or setting. Two experiments use it and are labelled: self-training (images only, transductive) and few-shot adaptation (some labels, cross-validated) |
| Noise floor | A baseline repeat with a recorded seed: two identical baselines differ by 0.14 Dice points |

Decision rules and abort conditions were written before each run, results folders are new for every run, and file hashes were recorded at launch.
Calibration of the statistical procedure is documented in [`docs/experiments/statistics.md`](docs/experiments/statistics.md).

## 3. Baseline reproduction

| Model | Epochs | Dice (internal) | HD95 mm | ASSD mm | Dice (external, pooled) |
|---|---|---|---|---|---|
| PanSegNet | 600 | **0.8505** | 6.37 | 1.337 | 0.7878 |
| nnU-Net | 600 | 0.8525 | 5.95 | 1.261 | 0.7900 |
| nnU-Net | 1000 | 0.8543 | 5.88 | 1.275 | 0.7919 |
| Authors' released weights (context) | n/a | n/a | n/a | n/a | 0.7904 |

The internal result is numerically consistent with the published five-fold value (85.0), and the per-centre external Dice (0.808, 0.790, 0.762) is close to the paper's own external results (0.816, 0.798, 0.762). The authors' released weights score 0.790 on the same cases; their training data are not documented to us. PanSegNet and plain nnU-Net are not distinguishable (paired Wilcoxon p between 0.71 and 0.93), and
longer training makes no difference. The internal-to-external gap is about six Dice points and about nine at the lowest-scoring centre (MCA).

## 4. Results

### 4.1 Overview of modifications

| Modification | Rationale | Outcome |
|---|---|---|
| Anatomy priors (neighbouring-organ pseudo-labels, reliability-aware loss) | Organ context should constrain the pancreas | No detectable improvement ([report](docs/experiments/anatomy_prior_supervision.md)) |
| Synthetic training images | More data, especially for hard cases | Negative: synthetic-only models reach 0.26 to 0.34 Dice on real scans ([report](docs/experiments/synthetic_data.md)) |
| Appearance randomisation | Robustness to scanner differences | No gain; internal HD95 slightly worse |
| Test-time bias-field correction | Cheap fix if the gap is an intensity effect | No change; with histogram matching, clearly worse |
| **Ensembling** | Reduce individual-model errors | **Small, consistent gain on both cohorts** |
| Self-training (pseudo-labels on external images) | Adapt without target labels | Equals the ensemble in one network (transductive) |
| **Few-shot adaptation** (48 labelled external cases per fold) | Adapt with a little target data | **External +0.88 points; internal unchanged; recall slightly lower** (adaptation) |

### 4.2 Main comparison

![Mean Dice by model](docs/figures/fig_results.png)

*Mean Dice per model; vertical axes are truncated to make differences visible, so read the printed values. Orange marks the transductive self-trained model.*

| Cohort | Baseline Dice | Six-model ensemble | Trimmed paired gain [95% interval], p |
|---|---|---|---|
| Internal (63 cases) | 0.8505 | 0.8587 | +0.0040 [+0.0021, +0.0072], p &lt; 0.001 |
| External (72 cases) | 0.7878 | 0.7952 | +0.0044 [+0.0022, +0.0067], p &lt; 0.001 |

| External metric | Baseline | Six-model ensemble | Self-trained single model |
|---|---|---|---|
| Dice | 0.7878 | 0.7952 | 0.7952 |
| HD95 (mm) | 10.07 | 7.26 | 7.36 |
| ASSD (mm) | 2.36 | 1.96 | 1.98 |
| Precision | 0.767 | 0.771 | 0.769 |
| Recall | 0.830 | 0.843 | 0.845 |

A four-member ensemble fixed before any ensemble result was seen gives +0.0036 on both cohorts. The gains are slightly below the +0.5-point bar set in advance, and part of the gain is ordinary
averaging: two seeds of the same model already give +0.14 (internal) and +0.18 (external). Full tables, per-centre results and statistics: [`docs/experiments/ensemble_and_adaptation.md`](docs/experiments/ensemble_and_adaptation.md).

### 4.3 Ensemble size and centre-level results

<table>
<tr>
<td align="center"><img src="docs/figures/fig_ensemble_curve.png" alt="Ensemble size curve" width="420"></td>
<td align="center"><img src="docs/figures/fig_centres.png" alt="External centres" width="420"></td>
</tr>
<tr>
<td align="center"><sub>Most of the gain arrives by three to four models.</sub></td>
<td align="center"><sub>Mean Dice on each external centre.</sub></td>
</tr>
</table>

### 4.4 Negative results

- **Synthetic data:** pre-set go criteria (synthetic-only Dice at least 0.60; mixed within 0.005 of real-only) both failed; mixed training scored 0.8339 against 0.8415 for real-only (trimmed difference -0.0082, p = 0.0006).
- **Appearance randomisation:** internal Dice 0.8564 (+0.0013, p = 0.52), external 0.7905 (+0.0016, p = 0.41), internal HD95 7.05 mm against 6.37 mm.
- **Test-time correction:** N4 correction left Dice unchanged (external 0.7867 against 0.7878); adding histogram matching reduced it (internal 0.8246, external 0.7627).
- **Transformer block:** plain nnU-Net single models and a pair of them in an ensemble match the PanSegNet baseline within noise (single fold, one run each, unseeded originals; see limitations).

### 4.5 Few-shot adaptation

Three folds over the 72 external cases (stratified by centre); each fold fine-tunes the baseline for 100 epochs on 250 training plus 48 external cases and is scored on the 24 it never saw.

| External metric | Baseline | Few-shot | Trimmed paired change [95% interval], p |
|---|---|---|---|
| Dice | 0.7878 | 0.7964 | +0.0088 [+0.0061, +0.0114], &lt; 0.001 |
| HD95 (mm) | 10.07 | 9.37 | -0.20 [-0.38, -0.003], 0.025 |
| ASSD (mm) | 2.36 | 2.14 | -0.094 [-0.20, -0.049], &lt; 0.001 |
| Precision | 0.767 | 0.786 | +0.019 [+0.012, +0.025], &lt; 0.001 |
| Recall | 0.830 | 0.824 | -0.006 [-0.011, -0.001], 0.026 |

Internal Dice is unchanged (0.8505 against 0.8504). Mean external Dice is close to the ensemble's (0.7952), and the ensemble has the lower mean HD95 (7.26 mm). This is adaptation with external labels, not generalisation to unseen centres.

### 4.6 Effect of training-set size

| Training cases | Internal Dice | External Dice | External HD95 (mm) |
|---|---|---|---|
| 62 (25%) | 0.815 | 0.763 | 14.94 |
| 125 (50%) | 0.838 | 0.775 | 12.55 |
| 250 (100%, mean of two seeds) | 0.851 | 0.789 | 9.82 |

Halving the training set from 250 to 125 cases costs about 1.1 trimmed Dice points on both cohorts. The model has not saturated at 250 cases. Each subset is one random draw trained once.

## 5. Qualitative results

Each panel shows the T1 image, the expert outline (cyan) and the model output (orange) on the axial slice with the largest annotated area. Cases were chosen from the largest per-case Dice gains of the ensemble over the baseline on each set,
plus the largest loss on each set, so the selection is not one-sided. The Dice shown in each title is the full 3D Dice; the slice value is also given because a single slice can differ from the volume score.

![Overview of selected cases](docs/figures/overview.png)

| Case | Set | Baseline 3D Dice | Ensemble 3D Dice | Figure |
|---|---|---|---|---|
| MCF_0034 | internal | 0.652 | 0.803 | [view](docs/figures/MCF_0034.png) |
| MCF_0114 | internal | 0.765 | 0.825 | [view](docs/figures/MCF_0114.png) |
| NYU_0070 | internal | 0.785 | 0.839 | [view](docs/figures/NYU_0070.png) |
| NYU_0139 | internal | 0.657 | 0.701 | [view](docs/figures/NYU_0139.png) |
| NYU_0095 (largest loss) | internal | 0.687 | 0.672 | [view](docs/figures/NYU_0095.png) |
| NWU_0004 | external | 0.283 | 0.513 | [view](docs/figures/NWU_0004.png) |
| MCA_0024 | external | 0.691 | 0.739 | [view](docs/figures/MCA_0024.png) |
| MCA_0016 | external | 0.647 | 0.672 | [view](docs/figures/MCA_0016.png) |
| NWU_0024 | external | 0.793 | 0.817 | [view](docs/figures/NWU_0024.png) |
| MCA_0010 (largest loss) | external | 0.456 | 0.406 | [view](docs/figures/MCA_0010.png) |

## 6. Discussion and limitations

**Interpretation.** Supervision, synthetic data and augmentation changes did not exceed the measured noise. Ensembling gives a small, reliable gain that saturates at three to four members, and a single self-trained network can carry it (transductively).
Labelled data from the target centres helped most, and the learning curve shows the model has not saturated at 250 training cases, so more annotated data is a more promising direction than the changes tested. The gap to unseen centres (about six points) is not closed by any approach.

**On the attention block.** In this reproduction, plain nnU-Net matched PanSegNet. This is an observation under our setup, not proof that the block is useless: the originals were trained without a fixed seed, we ran a single fold, and the paper's
own plain nnU-Net baseline scored about five points lower than ours, which suggests a different baseline configuration that we could not resolve.

**Limitations.**
- One of five folds; one run per model (two for the baseline). Single-model differences below about 0.15 Dice points cannot be distinguished from run-to-run noise.
- "No detectable difference" is not equivalence; no equivalence test was run.
- The ensemble gain (+0.40 internal, +0.44 external, trimmed) is below the pre-specified +0.5-point bar.
- Self-training results are transductive (external images, not labels, were seen in training); few-shot results use external labels in cross-validation. Few-shot was run once per fold and each learning-curve subset once.
- 63 internal cases from two centres and 72 external cases from three centres; intervals reflect case sampling only.
- The external gap is not closed by any approach tested.

## 7. Released checkpoints

Model weights are distributed as release assets of this repository (not committed to the git history) because of their size. Each file contains the network `state_dict` (fp32, no optimiser state).
All models were trained on fold 0 (centres 1-2, 250 training cases) with the final-epoch checkpoint; the first two rows are the reproduction.

| File | Role | Description | Dice internal | Dice external | Size (MB) | SHA-256 |
|---|---|---|---|---|---|---|
| `pansegnet_baseline_fold0.pt` | Reproduction | PanSegNet baseline (paper architecture), 600 epochs | 0.8505 | 0.7878 | 176 | `7000a00a88b3ca58...` |
| `nnunet_600ep_fold0.pt` | Reproduction | Plain nnU-Net, 600 epochs | 0.8525 | 0.7900 | 124 | `79bd181751af3f2e...` |
| `nnunet_1000ep_fold0.pt` | Reproduction | Plain nnU-Net, 1000 epochs | 0.8543 | 0.7919 | 124 | `80e8589f0b74c400...` |
| `pansegnet_seed777_fold0.pt` | Ensemble member | PanSegNet, seed 777 (baseline repeat) | 0.8519 | 0.7906 | 176 | `65d000215045635e...` |
| `pansegnet_domrand_fold0.pt` | Ensemble member | PanSegNet with appearance randomisation | 0.8564 | 0.7905 | 176 | `620d3eb1e02bb1f0...` |
| `pansegnet_anatprior_fold0.pt` | Ensemble member | PanSegNet with anatomy-prior supervision (15-class head; pancreas is class 1) | 0.8559 | 0.7896 | 176 | `3b0cb053f458c148...` |
| `pansegnet_selftrained_fold0.pt` | Best single model (transductive) | PanSegNet self-trained with pseudo-labelled external images | 0.8576 | 0.7952 | 176 | `36694485955f5b90...` |
| `nnunet_metadata.zip` | Metadata | `plans.pkl` and checkpoint metadata for all models | n/a | n/a | 0.1 | see `SHA256SUMS.txt` |

The best overall result is the **ensemble of the six non-transductive models** (the first six rows above): internal 0.8587, external 0.7952. The self-trained single model reaches the same external score in one network, but it saw the external test images (without labels) during training.
Full SHA-256 hashes are in `SHA256SUMS.txt` attached to the release.


**Using a checkpoint.** The files plug into the PanSegNet fork of nnU-Net v1.7.0. `nnunet_metadata.zip` holds the small `plans.pkl` and `model_final_checkpoint.model.pkl` files nnU-Net expects next to a checkpoint.

```bash
python scripts/inference/restore_nnunet_layout.py \
    --weights pansegnet_baseline_fold0.pt --metadata nnunet_metadata.zip \
    --name pansegnet_baseline_fold0 --results ./results

RESULTS_FOLDER=./results nnUNet_predict -i IMAGES_DIR -o OUTPUT_DIR \
    -t Task210_PancreasT1MRI -m 3d_fullres -f 0 \
    -tr nnTransUNetTrainerV2 -chk model_final_checkpoint --save_npz
```

Images must follow nnU-Net naming (`CASE_0000.nii.gz`). The restore script was verified by rebuilding the baseline from its released file and confirming that the prediction on a validation case is voxel-identical to the original (0 differing voxels).
For the ensemble, run every member with `--save_npz`, average the pancreas probability (class 1) after placing each cropped softmax back into the full volume using `crop_bbox` from the `.pkl` file, and threshold at 0.5 (see `scripts/ens_eval.py`).

## 8. Reproducing the experiments

Environment: the PanSegNet fork of nnU-Net v1.7.0 (editable install), PyTorch with CUDA, SimpleITK, medpy, SciPy. Scripts assume the layout of the original server (`/raid2/sidhart/...`); adjust the root path constants at the top of each script.

```bash
# 1. data: Task210 (313 centre-1/2 cases) from the public release; preprocessing with the authors' plans
nnUNet_plan_and_preprocess -t 210 -pl2d None

# 2. baseline (PanSegNet) and plain nnU-Net, fold 0
nnUNet_train 3d_fullres nnTransUNetTrainerV2 210 0
nnUNet_train 3d_fullres nnUNetTrainerV2_600ep 210 0

# 3. seeded baseline repeat and appearance randomisation (new trainers in scripts/nnunet_extensions/)
BASE_SEED=777    nnUNet_train 3d_fullres nnTransUNetTrainerV2_Seeded 210 0
DOMRAND_SEED=12345 nnUNet_train 3d_fullres nnTransUNetTrainerV2_DomRand 210 0

# 4. evaluation: per-case metrics, ensembles and statistics
python scripts/ens_eval.py <softmax_dir> <output_prefix>
python scripts/make_figures.py

# 5. few-shot adaptation and learning curve (task construction, training chain, scoring)
python scripts/experiments/make_tasks_216_218.py
bash scripts/experiments/ft_chain.sh
python scripts/experiments/eval_fewshot.py && python scripts/experiments/eval_learning_curve.py
```

Anatomy-prior and synthetic-data experiments are documented in [`docs/experiments/`](docs/experiments/). Unit tests: `pytest tests/` (CPU only).
A GPU run of 600 epochs takes about 13 to 15 hours on one GPU (about 82 s per epoch) and about 6.5 GB of memory.

## 9. Repository layout

| Path | Content |
|---|---|
| `README.md` | This document |
| `report/` | Final course report (`report.pdf`), LaTeX source and figures |
| `preprint/` | Preprint draft and matching single-column figures |
| `docs/paper/` | Copy of the original paper (Zhang et al., 2025; CC BY) |
| `docs/experiments/` | Per-experiment reports: ensembling and adaptation, anatomy priors, synthetic data, statistics, loss definition |
| `docs/figures/` | Figures used in this README and the qualitative overlays |
| `notebooks/` | Executed notebooks: results walkthrough (recomputes the paired statistics) and an attention demo |
| `scripts/` | Training extensions, evaluation, analysis, figure code; `scripts/data/` dataset download; `scripts/inference/` checkpoint export and restore |
| `third_party/PaNSegNet/` | Original PanSegNet model and trainer files (Apache 2.0), unmodified, with attribution |
| `data/sample/` | Two example cases (image and expert label) from the public dataset |
| `results/` | Per-case metrics and summaries |
| `tests/` | CPU unit tests |

## 10. Data availability and responsible use

**Dataset.** All experiments use the public **PanSegData** MRI release that accompanies the original paper: 767 abdominal MRI scans (385 T1-weighted, 382 T2-weighted) from five centres with expert pancreas labels.
It is hosted on the Open Science Framework: **https://osf.io/kysnj/** (licence **CC BY-NC 4.0**: attribution required, non-commercial use). We use only the T1 scans. No private or institutional data are used.

| Item | Link |
|---|---|
| Dataset (OSF) | https://osf.io/kysnj/ |
| T1 archive (4.3 GB) | https://osf.io/download/ch8ay/ |
| T2 archive (1.6 GB, not used here) | https://osf.io/download/bre8p/ |
| Dataset licence and citation text | https://osf.io/download/c9hkm/ |
| Original code | https://github.com/NUBagciLab/PaNSegNet |
| Original paper | https://doi.org/10.1016/j.media.2024.103382 (arXiv:2405.12367; copy in `docs/paper/`) |

**Download.** The data are large, so they are not stored in this repository. Use the helper script (streams to disk, checks sizes, unzips):

```bash
python scripts/data/download_pansegdata.py --out data/pansegdata --what license meta t1
```

Two example cases (image and expert label, one per cohort type) are in `data/sample/` for quick inspection, under the dataset's CC BY-NC 4.0 licence (see `data/README.md`).
Centre prefixes in the file names: NYU and MCF are centres 1-2 (training and internal validation, 313 labelled T1 cases); NWU, AHN and MCA are centres 3-5 (external test, 72 labelled T1 cases).
After unzipping, convert to nnU-Net v1 format as described in `third_party/PaNSegNet/README.md` and `scripts/make_train_task.py`.

**Responsible use.** This repository and its models are research artefacts. They are not validated for clinical use and must not be used for diagnosis or treatment decisions.

## 11. Citation

Original work:

```bibtex
@article{zhang2025pansegnet,
  title   = {Large-Scale Multi-Center {CT} and {MRI} Segmentation of Pancreas with Deep Learning},
  author  = {Zhang, Zheyuan and Keles, Elif and Durak, Gorkem and others and Bagci, Ulas},
  journal = {Medical Image Analysis},
  volume  = {99},
  pages   = {103382},
  year    = {2025},
  doi     = {10.1016/j.media.2024.103382}
}
```

This repository:

```bibtex
@misc{pansegnet_repro_2026,
  title        = {Reproducing and Extending {PanSegNet} for Pancreas Segmentation on T1-Weighted {MRI}},
  author       = {Sami, Sidhart and Maunawwar, Aliyan and Armughan, Hadi},
  url          = {https://github.com/SidhartSami/pansegnet-anatomy-priors},
  year         = {2026},
  howpublished = {Private research repository, Generative AI course project (AI4009)}
}
```

## 12. Roadmap and status

- Completed: reproduction, anatomy priors, synthetic data, appearance randomisation, test-time corrections, ensembling, self-training, ensemble-size analysis, qualitative analysis.
- Completed: learning curve (25% and 50% of the training data) and few-shot adaptation (three-fold cross-validation over the external set). Their checkpoints are not part of the release.
- Planned: five-fold training with several seeds for PanSegNet and plain nnU-Net, with a pre-declared equivalence margin, to test the architecture question properly; correspondence with the original authors about the baseline configuration.

---

<div align="center"><sub>Generative AI course project (AI4009). Research code released for reproducibility; see Section 10 before use.</sub></div>
