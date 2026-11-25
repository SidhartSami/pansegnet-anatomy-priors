# Experiment B results: anatomy-prior supervision vs the reproduced PanSegNet baseline (completed 21 Nov 2026)

Question: did adding reliability-aware anatomical supervision improve pancreas segmentation compared with our reproduced PanSegNet baseline, and by how much?

**Answer: no detectable improvement.** Mean Dice is 0.0053 higher (0.8558 against 0.8505), but the typical-case difference is essentially zero (10%-trimmed mean +0.0016, 95% interval -0.0019 to +0.0068,
sign-flip p = 0.36; median +0.0004) and the mean gain comes from a few cases. Boundary outliers are fewer (HD95 SD 5.5 to 3.4 mm), but no HD95 or ASSD difference is statistically distinguishable from zero.
This is one seed per arm and the baseline was not seed-matched, so a difference of this size cannot be separated from run-to-run noise. Internal validation only: the external cohort was not touched.
Pre-training audit: `the pre-training audit`. Run data: `results/anatprior_run1/`. Analysis code: `scripts/anatprior_analysis.py`.

## 1. Hypothesis and adaptation
Supervising the network with the neighbouring organs (13 QC-validated, header-repaired TotalSegmentator pseudo-labels, Task211) in addition to the unchanged ground-truth pancreas improves pancreas segmentation.
Changes relative to the baseline, and only these: (i) 14 foreground classes instead of 1 (pancreas = ground truth exactly, neighbours = pseudo-labels with per-case validity); (ii) the loss `PartialLabelDCandCE`
(`docs/experiments/partial_label_loss.md`): invalid organs merged into background for cross-entropy and excluded from Dice, Dice term = -(Dice_pancreas + 0.5 x mean Dice of valid organs), pancreas weight unchanged; (iii) forced-foreground sampling
restricted to the pancreas class; (iv) an explicit seed. Architecture, plans, split, schedule, optimiser, augmentation and checkpoint rule are the baseline's.

## 2. Audit findings and implementation changes
Audit (`the pre-training audit`): no problem changing the scientific meaning was found. Verified: pancreas labels identical to Task210 (313/313 raw; 63/63 evaluation files); images bit-identical after preprocessing;
no invalid organ written into any label (0 of 93 pairs); plans, split and schedule identical; no external case in training or validation (asserted at start-up).
Uncontrolled differences, which must accompany any claim: (1) the baseline had no fixed seed and no saved initial weights, so the comparison is not seed-matched; (2) the preprocessed pancreas label differs by 0.019% of voxels
(multi-class resampling); (3) the 15-class output layer; (4) the baseline's epoch times include GPU-sharing periods.
Code changes made for this run: seed and effective-config dump, hard assertions on data access and sampling, a supervisor with abort conditions fixed beforehand, five supervisor tests (57 CPU tests total pass), and a 20-iteration
smoke run of the real trainer class. The loss itself was not changed.

## 3. Configuration
Trainer `nnTransUNetTrainerV2_AnatPrior`; `nnUNet_train 3d_fullres ... 211 0`; PanSegNet (nnTransUNetTrainerV2 network); fold 0 (250 training / 63 validation cases); 600 epochs x 250 iterations; batch 2, patch 32x224x224;
SGD momentum 0.99 Nesterov, lr 0.01, poly 0.9, weight decay 3e-5; per-sample Dice (batch_dice False); forced foreground 0.33 (pancreas only); seed 12345; auxiliary Dice weight 0.5; no mixed precision; final-epoch checkpoint
(nnU-Net also writes `model_best`; it was NOT used); results in `/raid2/sidhart/pansegnet/anatprior_results/run1` (new folder); GPU 1 after an idle check. Effective config: `results/anatprior_run1/pack.json` (`config`),
file hashes at launch in `provenance`. Abort conditions (fixed before launch, none triggered): non-finite loss, disk < 20 GB, online pancreas Dice < 0.70 at epoch 50 or < 0.75 at epoch 100, projected wall time > 24 h.

## 4. Completion, runtime and GPU use
Started 20 Nov 10:23:38 UTC, finished 21 Nov 02:50:23 UTC; 600 of 600 epochs; exit code 0; no abort, no restart; wall time 16.45 h (training 15.87 h plus final validation). Epoch time: median 93.6 s, 95th percentile 109.4 s, maximum 117.2 s
(baseline: median 81.5 s, 14.73 h, with shared periods; the 15-class output cost about 15% more per epoch). GPU memory by nvidia-smi (1,965 samples every 30 s): peak 8.63 GB, median 7.74 GB (binary F3 runs: 6.5 GB); mean utilisation 92%
after the first 10 minutes. GPU 0 (another user's) was not used. Disk: 148 GB free on /raid2 afterwards (97% used). No non-finite loss or loss component.
Integrity: the MD5 of the trainer, loss, validity.json, splits, plans, dataset.json and the baseline trainer were identical at launch and after the run; the three historical result folders keep their original modification dates (only read).

## 5. Training and validation curves (`results/anatprior_run1/curves.png`)
- Online pancreas Dice (50 validation patches per epoch; noisy, one-epoch values vary by about 0.01-0.03): 0.5 at epoch 2, 0.7 at 7, 0.8 at 16 (baseline: 0.788 at epoch 24, so slightly earlier), 0.85 at 47. Values at epochs 49 / 99 / 199 / 299 / 399 / 499 / 599:
  0.831 / 0.850 / 0.849 / 0.846 / 0.847 / 0.848 / 0.878 (baseline 0.826 / 0.834 / 0.840 / 0.860 / 0.851 / 0.871 / 0.861). Mean of the last 10 epochs 0.8629 (SD 0.0083) against 0.8616 for the baseline: no difference.
  The final-epoch 0.878 is a single noisy reading.
- Total loss: training -1.34, validation -1.23 at the end (not comparable with the baseline's -0.92 / -0.83, which contain no auxiliary term).
- Components at full resolution (auxiliary weight 0.5): final training pancreas Dice 0.938 / organ Dice 0.906 (pancreas term -0.938, auxiliary term -0.453); validation pancreas Dice 0.863 / organ Dice 0.891 (terms -0.863 / -0.446).
  The auxiliary term is about 31-33% of the Dice objective throughout (31% at epoch 0, 33% at epoch 100 and at the end): it does not dominate, but it is a large share.
- Gap between training and validation pancreas Dice (0.938 against 0.863) is similar to the baseline's (training loss -0.916 against validation -0.83); no sign of extra overfitting.

## 6. Baseline against anatomy-prior (63 validation cases, final checkpoint, mirror TTA, no post-processing, same procedure for both)
| Metric | Baseline | Anatomy-prior | Paired difference: mean | 10%-trimmed mean [95% interval] | sign-flip p | median | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| Dice mean (median, SD) | 0.8505 (0.8728, 0.075) | 0.8558 (0.8724, 0.069) | +0.0053 | **+0.0016 [-0.0019, +0.0068]** | 0.356 | +0.0004 | 0.47 |
| HD95 mm mean (median, SD) | 6.37 (4.40, 5.50) | 5.42 (4.40, 3.42) | -0.95 | -0.13 [-0.51, +0.06] | 0.195 | 0.00 | 0.18 |
| ASSD mm mean (median, SD) | 1.337 (0.989, 0.989) | 1.193 (0.957, 0.745) | -0.14 | -0.026 [-0.120, +0.023] | 0.234 | -0.003 | 0.54 |
| Precision mean | 0.863 | 0.862 | -0.001 | -0.001 [-0.006, +0.004] | 0.66 | -0.001 | 0.59 |
| Recall mean | 0.846 | 0.857 | +0.011 | +0.005 [-0.0004, +0.013] | 0.054 | +0.005 | 0.032 |
Intervals reflect case sampling only. Five metrics were compared and none was designated before the run except Dice; the recall Wilcoxon p = 0.032 is not corrected for five comparisons and is not claimed as an effect
(it fits slightly higher recall at unchanged precision, which is the pattern one would expect if the organ context makes the model less conservative, but it is a hypothesis, not a result).
The primary metric is the pancreas Dice: both its sign-flip and Wilcoxon tests are far from significance.

## 7. Per-case comparison (`results/anatprior_run1/per_case_comparison.csv`)
- Dice change beyond +-0.02: 7 improved, 3 worsened, 53 unchanged; beyond +-0.05: 3 improved (NYU_0139 +0.135, NYU_0070 +0.065, MCF_0114 +0.056), none worsened. Largest drops: NYU_0095 -0.035, NYU_0106 -0.031, MCF_0058 -0.025.
- Typical case: median difference +0.0004; the mean excluding the three largest gains is +0.0013. The +0.0053 mean gain is therefore a small tail effect driven by three cases.
- Difficult cases: the six lowest-Dice baseline cases average 0.673 for the baseline and 0.711 for anatomy-prior; five improved (MCF_0102 0.599 to 0.638, MCF_0034 0.652 to 0.701, NYU_0139 0.657 to 0.793, MCF_0072 0.699 to 0.741), one fell (NYU_0095 0.686 to 0.651).
  Suggestive only: six cases, one seed, and these six were chosen from the baseline's low scores (regression to the mean also raises them).
- Boundary accuracy: median HD95 identical (4.40 mm); three cases improved by more than 5 mm and none worsened; mean HD95 -0.95 mm and SD 5.5 to 3.4 mm come from fewer boundary outliers. Not statistically distinguishable from zero (trimmed -0.13 mm, p = 0.20).
- Consistency: Dice SD 0.075 to 0.069 and HD95 SD 5.5 to 3.4. Cases with Dice >= 0.8: 51 and 50; below 0.5: none in either.
- By centre (Dice): MCF (37) 0.855 to 0.861, trimmed difference +0.0036 [-0.0016, +0.0105], p = 0.15; NYU (26) 0.844 to 0.849, trimmed difference -0.0002 [-0.0058, +0.0120], p = 0.95. No centre shows an effect.
Distinguished outcomes: typical-case improvement: none; tail-driven mean change: yes, small (three cases); boundary accuracy: fewer outliers, same median; consistency: slightly lower spread.

## 8. Statistical analysis
Procedure of `docs/experiments/statistics.md` (10%-trimmed mean of paired differences with a percentile bootstrap, 20,000 resamples, and a sign-flip test; Wilcoxon for the median). With 63 cases the procedure has about 93-97% power for a
trimmed-mean difference of +0.5 Dice points under its calibration assumptions, so the observed +0.16 points is below what this test could reliably detect; the interval excludes differences larger than about +0.7 points
and includes a loss of up to 0.2 points. Run-to-run variance is unmeasured, so even this interval understates the uncertainty about the effect of the method itself.

## 9. Interpretation, limitations and possible explanations
Outcome 2 of the brief (small or uncertain improvement). Compatible readings: (a) no effect, because the pancreas is already well segmented from the image and the extra organ labels add little; (b) a small boundary benefit (fewer HD95 outliers,
slightly higher recall) too small for one seed and 63 cases to confirm; (c) noise. The data cannot separate them. Limits: one seed per arm; the baseline is not seed-matched (and its initial weights are unrecoverable); 63 internal cases
from two centres; the external cohort, where an anatomical-prior benefit would be expected to matter most, has not been evaluated; the pseudo-labels are imperfect (13 of 14 organs valid in at least 90% of cases; 93 invalid pairs handled
by the loss); the 0.5 weight was approved without tuning and no other weight was tried; the auxiliary organ Dice (0.89 on validation) shows the network learns the organs, but not whether that helps the pancreas. Not tested: other weights,
fewer or other organs, external generalisation, a second seed. Checkpoint choice: the final epoch for both models; the validation set was never used for selection.

## 10. Recommended next step
Do not add techniques. The most informative single experiment is a baseline seed repeat (PanSegNet, Task210, a different seed, about 15 GPU-hours): it measures how much of a 0.005 mean Dice difference and of the HD95 tail effects is seed noise, which determines
whether anything seen here is above noise. A second anatomy-prior seed would be the next step if the repeat shows the noise is small. External evaluation of B (inference only, about 1 h) is the other candidate, but should only follow
a frozen configuration and separate approval. Nothing further has been started.
