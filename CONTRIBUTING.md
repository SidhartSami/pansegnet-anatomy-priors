# Contributing to PanSegNet Anatomy Priors & Few-Shot Adaptation

Thank you for your interest in contributing to this research repository. This project is committed to reproducible, open-science medical image computing.

## Development Principles & Reproducibility Contract

1. **Pre-specified Decision Rules:** In accordance with our study protocol, all experiment goals, statistical evaluation thresholds (e.g., minimum +0.50 Dice gain, trimmed bootstrap intervals), and abort criteria must be written prior to running experiments.
2. **Deterministic Evaluation:** All benchmark scoring must use the exact fold splits, common preprocessed resolutions, and seed tracking documented in `docs/experiments/statistics.md`.
3. **Commit Atomicity:** Commits should follow the [Conventional Commits](https://www.conventionalcommits.org/) specification (`feat:`, `fix:`, `test:`, `docs:`, `data:`, `chore:`, `refactor:`). Avoid grouping unrelated tasks into monolithic commits.

## Getting Started

### Local Setup
```bash
# Clone the repository
git clone https://github.com/SidhartSami/pansegnet-anatomy-priors.git
cd pansegnet-anatomy-priors

# Create a clean virtual environment
conda create -n pansegnet python=3.10 -y
conda activate pansegnet

# Install dependencies
pip install -r requirements.txt  # or install PyTorch with CUDA, SimpleITK, medpy, scipy
```

### Running the Test Suite
Before submitting any changes, verify that all CPU unit tests pass:
```bash
python tests/run_all.py
```

### Code Style
- Follow PEP 8 guidelines.
- Ensure all public functions and experiment drivers include docstrings explaining inputs, outputs, and dataset identifiers.

## Responsible Medical Data Use
This repository uses the public **PanSegData** collection (CC BY-NC 4.0). Do not commit raw medical scan volumes, protected health information (PHI), or large model checkpoints to git. Checkpoints should be hosted via GitHub Releases.
