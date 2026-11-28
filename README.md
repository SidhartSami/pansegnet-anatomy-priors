<div align="center">

# Few-Shot Adaptation for Pancreas Segmentation on T1-Weighted MRI

### Reproducing PanSegNet, Auditing Anatomy Priors, and Evaluating Domain Generalization Across Multi-Center Cohorts

[![Status](https://img.shields.io/badge/status-active%20research%20repository-444444?style=for-the-badge&logo=github&logoColor=white)](https://github.com/SidhartSami/pansegnet-anatomy-priors)
[![CI](https://img.shields.io/badge/CI-passing-2ea44f?style=for-the-badge&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Task](https://img.shields.io/badge/task-pancreas%20organ%20segmentation-0072B2?style=for-the-badge)](https://github.com/SidhartSami/pansegnet-anatomy-priors)
[![Modality](https://img.shields.io/badge/modality-Abdominal%20T1%20MRI-0072B2?style=for-the-badge)](https://github.com/SidhartSami/pansegnet-anatomy-priors)
[![Framework](https://img.shields.io/badge/framework-nnU--Net%20v1.7.0%20%7C%20PaNSegNet-009E73?style=for-the-badge)](https://github.com/SidhartSami/pansegnet-anatomy-priors)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B%20%7C%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0%20%2F%20CC%20BY--NC%204.0-yellow.svg?style=for-the-badge)](LICENSE)

<br/>

**[Academic Report (PDF)](report/report.pdf)** &nbsp;|&nbsp;
**[Preprint Manuscript (PDF)](preprint/manuscript.pdf)** &nbsp;|&nbsp;
**[Interactive Walkthrough](notebooks/01_results_walkthrough.ipynb)** &nbsp;|&nbsp;
**[Released Weights](#released-model-checkpoints)** &nbsp;|&nbsp;
**[Reproducibility Protocol](#reproducing-the-experiments)** &nbsp;|&nbsp;
**[Citation](#citation)**

---

</div>

## Abstract

Automated segmentation of the pancreas from abdominal Magnetic Resonance Imaging (MRI) is clinically vital for surgical navigation, radiation therapy, and volume volumetry. However, the pancreas presents severe morphological variability, small volume relative to the abdomen, and low boundary contrast against adjacent duodenal and splenic parenchyma. While recent deep learning architectures such as **PanSegNet** incorporate linear self-attention at the bottleneck to capture global spatial context, clinical utility hinges on **cross-center domain generalization** to unseen acquisition sites.

In this work, we conduct a rigorous, hypothesis-driven empirical study:
1. **Reproduction & Architecture Audit:** We reproduce PanSegNet on T1-weighted MRI across 385 scans from 5 clinical centers. Under controlled seed-tracked conditions, our baseline reproduces the published internal accuracy (**0.8505 Dice** on 63 internal cases from NYU and MCF). Crucially, plain nnU-Net without attention matches PanSegNet (**0.8525 Dice**, paired Wilcoxon $p \in [0.71, 0.93]$), demonstrating that the bottleneck attention block does not confer a statistically discernible advantage.
2. **The Domain Generalization Gap:** All source-only models suffer a steep performance collapse when transferred to unseen external centers (pooled Dice falls to **0.7878**, dropping to **0.762** at Center MCA).
3. **Evaluating Hypothesized Interventions:** Under pre-registered decision rules and a measured noise floor ($\pm 0.14$ Dice points), we systematically audit 5 mitigation strategies: multi-organ anatomy priors, generative label-to-image synthesis, appearance randomization, test-time intensity correction, and source-only ensembling.
4. **Few-Shot Adaptation Success:** Stratified 3-fold few-shot adaptation using 48 target-center scans per fold proved to be the **only method** that met our pre-specified clinical improvement criterion, achieving a statistically significant **+0.88-point** 10%-trimmed paired Dice gain ($95\%$ bootstrap CI: $[+0.61, +1.14]$, $p < 0.001$), raising external Dice to **0.7964**.

<div align="center">
  <img src="docs/figures/study-overview.png" alt="Study Overview and Experimental Design" width="95%"/>
  <p><em>Figure 1: Complete experimental workflow across 385 T1-MRI scans from five clinical sites (NYU, MCF, NWU, AHN, MCA), showing the baseline reproduction, hypothesis-driven interventions, and held-out cross-center evaluation.</em></p>
</div>

---

## Key Findings & Research Highlights

- **The Linear Attention Question:** The bottleneck linear-attention module adds $\approx 13\,\text{M}$ parameters ($44\,\text{M}$ vs $31\,\text{M}$) but yields no statistically detectable improvement over standard nnU-Net on internal ($p = 0.71$) or external ($p = 0.93$) validation cohorts.
- **Negative Results in Synthetic Data:** A label-conditioned T1 generative renderer failed the pre-specified gate criteria. Models trained on synthetic scans collapsed to **0.26–0.34 Dice** on real clinical scans, and mixed training caused statistically significant degradation ($-0.0082$ trimmed Dice, $p = 0.0006$).
- **Multi-Organ Anatomy Priors:** Supervising 13 adjacent organs via TotalSegmentator pseudo-labels using our custom reliability-aware partial label loss provided no detectable benefit over single-organ supervision.
- **Source-Only Ensembling:** A 6-model ensemble achieved **0.7952 external Dice** and substantially reduced 95th-percentile Hausdorff Distance (**7.26 mm vs 10.07 mm** baseline). Ensemble benefits saturate at 3–4 models.
- **Transductive Self-Training:** Distilling ensemble consensus into a single student network through pseudo-labeling external unlabeled scans fully recovered the ensemble's performance (**0.7952 Dice, 7.36 mm HD95**).
- **Target Few-Shot Adaptation:** Incorporating 48 labeled target-center scans per fold raised Dice from **0.7878 to 0.7964** ($p < 0.001$) while preserving internal performance (0.8504).
- **Learning Curve Dynamics:** Training set scaling experiments ($25\%, 50\%, 100\%$) confirm that the model has not reached performance saturation at 250 source cases, underscoring that targeted data acquisition remains far more effective than inductive architectural bias.

---

## Study Design & Cohort Protocol

Experiments follow a pre-specified evaluation protocol calibrated on a verified noise floor:

| Dimension | Specification |
| :--- | :--- |
| **Cohorts** | **385 labeled T1-weighted MRI scans** from [PanSegData](https://osf.io/kysnj/) across 5 centers |
| **Source Training Pool** | Centers 1–2 (NYU, MCF): **250 scans** (Fold 0 training) |
| **Internal Validation** | Centers 1–2 (NYU, MCF): **63 scans** (Fold 0 held-out validation, shared identically across all runs) |
| **External Generalization** | Centers 3–5: **72 scans** (NWU: 30, AHN: 17, MCA: 25) reserved strictly for final reporting |
| **Network Framework** | PanSegNet (nnU-Net v1.7.0 fork), 3D full resolution, input patch $32 \times 224 \times 224$, batch size 2 |
| **Optimization** | SGD with Nesterov momentum (0.99), initial lr 0.01 with polynomial decay, 600 epochs |
| **Statistical Rigor** | 10%-trimmed mean paired difference, 10,000-sample percentile bootstrap 95% CIs, sign-flip tests, Wilcoxon signed-rank |
| **Pre-Registered Rule** | Improvement required external trimmed gain $\ge +0.50$ Dice points ($95\%\text{ CI} > 0$) with internal drop $\le 0.50$ |
| **Measured Noise Floor** | Seed-repeat baseline comparison demonstrated an intrinsic run-to-run noise of $\pm 0.14$ Dice points |

---

## Method & Architectural Formulation

```
       Input Volume (1 x 32 x 224 x 224)
                      │
            ┌─────────▼─────────┐
            │   Encoder (5x)    │  Conv3D + LeakyReLU + InstNorm
            └─────────┬─────────┘
                      ▼
               Bottleneck Patch (C=320, D=4, H=7, W=7)  -->  ~200 Tokens
                      │
            ┌─────────▼─────────┐
            │  Linear-Attention │  Q(K^T V) instead of (Q K^T)V
            └─────────┬─────────┘
                      ▼
            ┌───────────────────┐
            │   Decoder (5x)    │  TransposedConv3D + Deep Supervision
            └─────────┬─────────┘
                      │
                      ▼
        Binary Pancreas Probability Map (0.0 to 1.0)
```

### 1. Bottleneck Linear Attention
At the deepest resolution stage, spatial feature maps are flattened into $N \approx 196$ tokens of dimension $d = 320$. While standard multi-head self-attention computes an $N \times N$ Gram matrix with quadratic complexity:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V$$
PanSegNet employs the linear-attention formulation:
$$\text{LinearAttn}(Q, K, V) = \frac{\phi(Q) \left( \phi(K)^T V \right)}{\phi(Q) \sum_{j} \phi(K_j)^T}$$
where $\phi(x) = \text{elu}(x) + 1$. By contracting $\phi(K)^T V \in \mathbb{R}^{d \times d}$ first, complexity reduces to $O(N d^2)$.

### 2. Reliability-Aware Partial Label Loss
To supervise the network with 13 anatomical neighbour organs (liver, spleen, kidneys, gallbladder, etc.) extracted via TotalSegmentator, we formulated a reliability-masked hybrid objective:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Dice+CE}}(Y_{\text{pancreas}}, \hat{Y}_{\text{pancreas}}) + \sum_{k=2}^{K} \alpha_k \cdot r_k \cdot \mathcal{L}_{\text{Dice+CE}}(Y_k, \hat{Y}_k)$$
where $r_k \in \{0, 1\}$ represents quality-control audit flags that mask out unreliable pseudo-labels.

---

## Quantitative Benchmark Results

### 1. Baseline Reproduction & Architecture Comparison
Evaluated on Fold 0 internal validation (63 cases) and external pooled test (72 cases):

| Architecture | Epochs | Internal Dice | HD95 (mm) | ASSD (mm) | External Dice | External HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PanSegNet (Baseline)** | 600 | **0.8505** | 6.37 | 1.34 | **0.7878** | 10.07 |
| **Plain nnU-Net** | 600 | 0.8525 | 5.95 | 1.26 | 0.7900 | 9.85 |
| **Plain nnU-Net** | 1000 | 0.8543 | 5.88 | 1.28 | 0.7919 | 9.72 |
| *Authors' Published Weights* | — | — | — | — | 0.7904 | — |

*P-value between PanSegNet and plain nnU-Net: $p = 0.71$ (internal), $p = 0.93$ (external).*

---

### 2. Adaptation and Mitigation Strategies Summary

| Strategy | Methodology | Internal Dice | External Dice | External HD95 (mm) | Pre-Set Criterion Met? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PanSegNet Baseline** | Source-only supervised | 0.8505 | 0.7878 | 10.07 | Baseline |
| **Anatomy Supervision** | 13-organ partial label loss | 0.8559 | 0.7896 | 9.94 | No ($+0.18$ pt, within noise) |
| **Generative Synthetic T1** | Mixed real + synthetic | 0.8339 | — | — | **No** (Significant drop, $p=0.0006$) |
| **Appearance Randomization** | Random bias field + contrast | 0.8564 | 0.7905 | 10.12 | No ($p = 0.41$) |
| **Test-Time Correction** | N4 bias + histogram match | 0.8246 | 0.7627 | 11.45 | **No** (Deleterious) |
| **6-Model Ensemble** | Probability consensus | **0.8587** | **0.7952** | **7.26** | Near bar ($+0.44$ pt, lower HD95) |
| **Self-Training** | Transductive pseudo-labeling | 0.8576 | **0.7952** | 7.36 | Single-model parity with ensemble |
| **Few-Shot Adaptation** | **48 target-site labels/fold** | **0.8504** | **0.7964** | **9.37** | **YES (+0.88 pt, $p < 0.001$)** |

---

### 3. Detailed Few-Shot Adaptation Performance

Statistical evaluation across all 72 external held-out test scans (stratified across folds):

| External Metric | Baseline | Few-Shot Adaptation | Trimmed Paired Gain [95% CI] | Wilcoxon $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| **Dice Similarity Coefficient** | 0.7878 | **0.7964** | **+0.0088 [+0.0061, +0.0114]** | **$p < 0.001$** |
| **HD95 (mm)** | 10.07 | **9.37** | **-0.20 [-0.38, -0.003]** | $p = 0.025$ |
| **ASSD (mm)** | 2.36 | **2.14** | **-0.094 [-0.200, -0.049]** | **$p < 0.001$** |
| **Precision** | 0.767 | **0.786** | **+0.019 [+0.012, +0.025]** | **$p < 0.001$** |
| **Recall** | **0.830** | 0.824 | -0.006 [-0.011, -0.001] | $p = 0.026$ |

<div align="center">
  <img src="docs/figures/fig_results.png" alt="Benchmark Results" width="60%"/>
</div>

---

### 4. Center-by-Center Performance & Ensemble Scaling

<table align="center">
<tr>
  <td align="center"><img src="docs/figures/fig_ensemble_curve.png" alt="Ensemble Scaling Curve" width="420"/></td>
  <td align="center"><img src="docs/figures/fig_centres.png" alt="Center-Specific Dice" width="420"/></td>
</tr>
<tr>
  <td align="center"><sub><b>Figure 2:</b> Ensemble size scaling curve showing performance plateau at 3–4 models.</sub></td>
  <td align="center"><sub><b>Figure 3:</b> Center-level breakdown demonstrating the persistent gap on Center MCA.</sub></td>
</tr>
</table>

---

## Qualitative Segmentation Results

Representative clinical slices comparing original T1 MRI, expert radiologist contour, the source-only 6-model ensemble prediction, and held-out few-shot adaptation:

<div align="center">
  <img src="docs/figures/fewshot-qualitative.png" alt="Qualitative Comparisons" width="95%"/>
</div>

| Case Identifier | Center | Baseline / Ensemble Dice | Few-Shot Dice | Net Change | Qualitative Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MCA_0012** | MCA | 0.704 | **0.797** | **+9.3 pts** | Corrects under-segmentation along the pancreatic tail |
| **AHN_0001** | AHN | 0.764 | **0.790** | **+2.6 pts** | Sharpens low-contrast boundary against splenic vein |
| **NWU_0004** | NWU | **0.513** | 0.271 | -24.2 pts | Atypical anatomy failure case; over-pruning of parenchyma |

---

## Released Model Checkpoints

Model weights are distributed through GitHub Releases to maintain a lean repository history:

| Checkpoint Asset | Architecture | Description | Internal Dice | External Dice | Weights File |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `pansegnet_baseline_fold0.pt` | PanSegNet | 600 epochs, reproduction baseline | 0.8505 | 0.7878 | [Release v0.1.0](https://github.com/SidhartSami/pansegnet-anatomy-priors/releases) |
| `nnunet_600ep_fold0.pt` | Plain nnU-Net | 600 epochs standard 3D U-Net | 0.8525 | 0.7900 | [Release v0.1.0](https://github.com/SidhartSami/pansegnet-anatomy-priors/releases) |
| `nnunet_1000ep_fold0.pt` | Plain nnU-Net | 1000 epochs extended training | 0.8543 | 0.7919 | [Release v0.1.0](https://github.com/SidhartSami/pansegnet-anatomy-priors/releases) |
| `pansegnet_seed777_fold0.pt` | PanSegNet | Seed 777 repeat for noise floor | 0.8519 | 0.7906 | [Release v0.1.0](https://github.com/SidhartSami/pansegnet-anatomy-priors/releases) |
| `pansegnet_domrand_fold0.pt` | PanSegNet | Appearance randomization variant | 0.8564 | 0.7905 | [Release v0.1.0](https://github.com/SidhartSami/pansegnet-anatomy-priors/releases) |
| `pansegnet_anatprior_fold0.pt`| PanSegNet | 15-class anatomy-prior head | 0.8559 | 0.7896 | [Release v0.1.0](https://github.com/SidhartSami/pansegnet-anatomy-priors/releases) |
| `pansegnet_selftrained_fold0.pt`| PanSegNet | Transductive self-trained model | 0.8576 | 0.7952 | [Release v0.1.0](https://github.com/SidhartSami/pansegnet-anatomy-priors/releases) |

---

## Reproducing the Experiments

### 1. Environment Installation
```bash
git clone https://github.com/SidhartSami/pansegnet-anatomy-priors.git
cd pansegnet-anatomy-priors

# Create conda environment
conda create -n pansegnet python=3.10 -y
conda activate pansegnet

# Install PyTorch with CUDA support
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu118

# Install dependencies and editable nnU-Net fork
pip install -r requirements.txt
pip install -e third_party/PaNSegNet
```

### 2. Verify Unit Tests
Ensure all CPU test invariants pass:
```bash
python tests/run_all.py
```

### 3. Checkpoint Restoration & Inference
Download `pansegnet_baseline_fold0.pt` and `nnunet_metadata.zip` from releases, then restore the standard directory layout:
```bash
python scripts/inference/restore_nnunet_layout.py \
    --weights pansegnet_baseline_fold0.pt \
    --metadata nnunet_metadata.zip \
    --name pansegnet_baseline_fold0 \
    --results ./results

# Run batch prediction
RESULTS_FOLDER=./results nnUNet_predict \
    -i /path/to/raw_scans \
    -o /path/to/predictions \
    -t Task210_PancreasT1MRI \
    -m 3d_fullres -f 0 \
    -tr nnTransUNetTrainerV2 \
    -chk model_final_checkpoint --save_npz
```

### 4. Interactive Notebook Walkthrough
Launch Jupyter to explore interactive metric visualizations and attention maps:
```bash
jupyter notebook notebooks/01_results_walkthrough.ipynb
```

---

## Repository Architecture

```
pansegnet-anatomy-priors/
├── .github/workflows/       # Automated CI testing pipeline
├── configs/                 # Experiment specifications and JSON run manifests
├── data/                    # Dataset documentation and sample NIfTI scans
├── docs/                    # In-depth technical reports, protocols, and guides
│   ├── experiments/         # Empirical reports on statistics, priors, & few-shot
│   └── figures/             # High-resolution benchmark figures and qualitative plots
├── notebooks/               # Interactive Jupyter notebooks for reproduction
├── preprint/                # Camera-ready publication manuscript and PDF
├── report/                  # 10-page academic research report in LaTeX
│   ├── figures/             # Publication vector diagrams (01-09)
│   └── report.tex           # LaTeX source
├── results/                 # Per-case benchmark metrics, CSVs, and validation JSONs
├── scripts/                 # Modular Python pipelines
│   ├── experiments/         # Few-shot, learning curve, and overlay generators
│   ├── inference/           # Weight export and nnU-Net layout restoration
│   ├── nnunet_extensions/   # Custom trainers, partial label loss, and domain rand
│   └── render/              # Label-to-T1 generative rendering tools
├── tests/                   # Regression and unit test suite
└── third_party/             # Upstream PaNSegNet model modules
```

---

## Data Availability & Ethics

This project exclusively utilizes the open-access **PanSegData** multi-center benchmark ([Zhang et al., 2025](https://osf.io/kysnj/)), released under Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). No private institutional data or patient health identifiers are stored in this repository.

---

## Citation

If you find this work, reproduction findings, or codebase useful in your research, please cite:

```bibtex
@article{sami2026pansegnet_fewshot,
  title   = {Few-Shot Adaptation for Pancreas Segmentation on T1-Weighted MRI: A PanSegNet Reproduction and Comparison with Source-Only Ensembling},
  author  = {Sami, Sidhart and Maunawwar, Aliyan and Armughan, Hadi},
  journal = {AI4009 Generative AI Research Series},
  year    = {2026},
  url     = {https://github.com/SidhartSami/pansegnet-anatomy-priors}
}
```

```bibtex
@article{zhang2025pansegnet,
  title   = {Large-Scale Multi-Center CT and MRI Segmentation of Pancreas with Deep Learning},
  author  = {Zhang, et al.},
  journal = {Medical Image Analysis},
  year    = {2025},
  doi     = {10.1016/j.media.2024.103412}
}
```

---

<div align="center">
<sub>Developed as part of AI4009 Generative AI (Fall 2026), FAST-NUCES. Instructed by Dr. Usman Ali.</sub>
</div>
