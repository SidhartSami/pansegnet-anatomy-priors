# Ensembling, domain randomisation (arm C) and a seed repeat: results (23 Nov 2026)

Question: can we beat the reproduced PanSegNet baseline (Dice 0.8505 internal, 0.7878 external), improving Dice without worsening HD95, ASSD, precision or recall?

**Answer: an ensemble gives a small, consistent improvement on both cohorts. No single new model does.**
Six-model ensemble against the baseline, 10%-trimmed mean of paired Dice differences (percentile bootstrap, sign-flip test):
internal (63 cases) +0.0040 [+0.0021, +0.0072], p < 0.001; external (72 cases) +0.0044 [+0.0022, +0.0067], p < 0.001. Mean Dice 0.8505 to 0.8587 internal and 0.7878 to 0.7952 external.
HD95, ASSD, precision and recall all move in the good direction (tables below). The gain is about 0.4 Dice points, slightly under the +0.5 bar fixed before arm C, so we describe it as
small and consistent, not as meeting the plan's success criterion.

## 1. What was run
- Arm C: PanSegNet with random monotone intensity remapping, bias field, through-plane blur and random 3x3x3 convolution added to the training augmentation (real images only, Task210, seed 12345).
  600 epochs, median 179 s per epoch (GPU shared with the seed repeat), exit code 0, no abort.
- Seed repeat: the baseline trainer with a recorded seed (777), 600 epochs, completed. Purpose: measure run-to-run noise.
- Ensembles: equal-weight mean of the pancreas probability, threshold 0.5, mirror TTA, final checkpoints, no post-processing. The primary set `E4_primary` (PanSegNet, nnU-Net 1000, nnU-Net 600, anatomy-prior B)
  was fixed before any ensemble result was seen. The sets involving the seed repeat and arm C were declared before those models were evaluated (see `scripts/ens_eval.py`, `ens_eval_ext.py` and the v2 variants on the server).
- External cohort (NWU, AHN, MCA; 72 labelled cases) used for final reporting only. No model or ensemble was chosen with it.

## 2. Internal validation, 63 cases (paired against the reproduced baseline)
| Model / ensemble | Dice | Dice diff, trimmed [95% interval], p | HD95 mm | ASSD mm | Precision | Recall |
|---|---|---|---|---|---|---|
| Baseline PanSegNet | 0.8505 | reference | 6.37 | 1.336 | 0.863 | 0.846 |
| Baseline, seed repeat | 0.8519 | -0.0010 [-0.0036, +0.0014], 0.43 | 5.93 | 1.310 | 0.862 | 0.849 |
| Arm C (domain randomisation) | 0.8564 | +0.0013 [-0.0025, +0.0060], 0.52 | 7.05 | 1.370 | 0.857 | 0.862 |
| Anatomy-prior B | 0.8559 | +0.0017 [-0.0018, +0.0067], 0.32 | 5.42 | 1.188 | 0.864 | 0.856 |
| nnU-Net 1000 ep | 0.8543 | -0.0002 [-0.0027, +0.0032], 0.88 | 5.88 | 1.275 | 0.867 | 0.849 |
| nnU-Net 600 ep | 0.8525 | -0.0001 [-0.0026, +0.0024], 0.93 | 5.95 | 1.262 | 0.862 | 0.850 |
| Ensemble PanSegNet + seed repeat | 0.8530 | +0.0014 [+0.0003, +0.0028], 0.017 | 5.92 | 1.287 | 0.864 | 0.849 |
| Ensemble PanSegNet + arm C | 0.8579 | +0.0032 [+0.0012, +0.0065], <0.001 | 5.62 | 1.198 | 0.865 | 0.857 |
| Ensemble E4 (pre-specified primary) | 0.8570 | +0.0036 [+0.0017, +0.0067], <0.001 | 5.83 | 1.223 | 0.869 | 0.853 |
| **Ensemble of all six** | **0.8587** | **+0.0040 [+0.0021, +0.0072], <0.001** | 5.69 | 1.204 | 0.868 | 0.856 |

## 3. External cohort, 72 cases, pooled (final reporting only)
| Model / ensemble | Dice | Dice diff, trimmed [95% interval], p | HD95 mm | ASSD mm | Precision | Recall |
|---|---|---|---|---|---|---|
| Baseline PanSegNet | 0.7878 | reference | 10.07 | 2.36 | 0.767 | 0.830 |
| Baseline, seed repeat | 0.7906 | +0.0007 [-0.0022, +0.0034], 0.63 | 9.58 | 2.18 | 0.767 | 0.837 |
| Arm C | 0.7905 | +0.0016 [-0.0022, +0.0054], 0.41 | 8.22 | 2.18 | 0.760 | 0.847 |
| Anatomy-prior B | 0.7896 | -0.0014 [-0.0053, +0.0025], 0.48 | 7.74 | 2.04 | 0.762 | 0.843 |
| nnU-Net 1000 ep | 0.7919 | +0.0014 [-0.0009, +0.0040], 0.22 | 7.43 | 2.01 | 0.769 | 0.838 |
| nnU-Net 600 ep | 0.7900 | +0.0002 [-0.0023, +0.0027], 0.86 | 8.52 | 2.12 | 0.763 | 0.840 |
| Ensemble PanSegNet + seed repeat | 0.7911 | +0.0018 [+0.0003, +0.0034], 0.014 | 9.45 | 2.17 | 0.769 | 0.835 |
| Ensemble PanSegNet + arm C | 0.7931 | +0.0035 [+0.0015, +0.0055], <0.001 | 9.50 | 2.17 | 0.768 | 0.842 |
| Ensemble E4 (pre-specified primary) | 0.7946 | +0.0036 [+0.0017, +0.0058], <0.001 | 7.33 | 1.96 | 0.771 | 0.840 |
| **Ensemble of all six** | **0.7952** | **+0.0044 [+0.0022, +0.0067], <0.001** | **7.26** | **1.96** | 0.771 | 0.843 |
Per centre, all six: NWU 0.819, AHN 0.797, MCA 0.766 (baseline 0.808, 0.790, 0.762). Cases changed by more than 0.02 Dice: 6 improved, 1 worsened.

## 4. Reading
- Single models: none beats the baseline beyond noise on either cohort. The seed repeat differs from the baseline by 0.0014 mean Dice internally and 0.0028 externally, which is the size of the effects seen for B and C. Arm C raised internal HD95 (7.05 against 6.37 mm), so by the rule of not trading one metric for another it is not an improvement internally; externally its HD95 is lower (8.22).
- Ensembling: the gain is consistent across internal and external cohorts and across metrics (external HD95 10.07 to 7.26 mm, ASSD 2.36 to 1.96, recall and precision both up).
- Part of the gain is plain variance reduction: two copies of the same architecture with different seeds already give +0.14 (internal) and +0.18 (external) trimmed points; the further increase comes from adding different models. So the benefit is mostly the usual ensembling effect, not evidence for domain randomisation or anatomy priors as methods.
- Cost: an ensemble of six needs six forward passes (inference only; training the extra models took about 15 GPU-hours each).
- Limits: one fold, one seed per arm except the baseline pair, intervals reflect case sampling only, the six-model set was a superset assembled after the models existed (E4 is the pre-specified primary and gives +0.0036 on both cohorts), the 0.5-point plan bar is not met (+0.40 and +0.44), the paper's own comparisons use different splits, and the external cohort has a pronounced domain gap (0.79 against 0.85) that no model here closes.

Raw data: `results/ensemble_arm_c/` (per-case and summary JSON for both cohorts, run metrics).

## 5. Inference-time intensity normalisation (23 Nov 2026, no training, rule fixed before the run)
Baseline PanSegNet on N4-corrected (`n4`) and N4 plus histogram-matched (`n4hm`) inputs, same 63 internal and 72 external cases, paired against unchanged inputs (script `scripts/norm_test/`).
| Variant | Internal Dice (base 0.8505) | External Dice (base 0.7878) | External HD95 (base 10.08) |
|---|---|---|---|
| N4 | 0.8509, trimmed diff -0.0002 [-0.0012, +0.0007] | 0.7867, -0.0010 [-0.0021, +0.0000] | 10.16 |
| N4 + histogram matching | 0.8246, -0.0227 [-0.0292, -0.0172] | 0.7627, -0.0187 [-0.0275, -0.0119] | 10.73 |
Neither meets the rule (external gain >= +0.005). N4 changes nothing; histogram matching hurts on both cohorts (recall -0.026 / -0.020). Reading: the external gap is not a simple global intensity or bias-field effect, consistent with arm C not helping.

## 6. Self-training (unsupervised adaptation) (completed 24 Nov 2026)
Single PanSegNet trained on the 250 original training cases plus the 72 external images with PSEUDO-labels from the six-model ensemble (threshold 0.5, all 72 used, no filtering, nothing tuned; external ground truth never read in training);
same split, plans (forced identical to the baseline's), schedule and optimiser; seed 12345; 600 epochs, 15.6 h, no abort. Scripts: `scripts/selftrain/`. IMPORTANT: this is transductive. The student saw the external test IMAGES (not their labels), so its external numbers are adaptation results, not generalisation to unseen centres.
| Cohort | Baseline Dice | Self-trained Dice | Trimmed diff [95% interval], p | HD95 mm (base to student) | ASSD | Recall |
|---|---|---|---|---|---|---|
| Internal (63) | 0.8505 | 0.8576 | +0.0019 [-0.0005, +0.0049], 0.12 | 6.37 to 5.75 | 1.336 to 1.213 | 0.846 to 0.861 |
| External (72, transductive) | 0.7878 | 0.7952 | +0.0046 [+0.0022, +0.0071], <0.001 | 10.07 to 7.36 | 2.36 to 1.98 | 0.830 to 0.845 |
Per centre (external): NWU 0.808 to 0.818, AHN 0.790 to 0.797, MCA 0.762 to 0.766. Cases changed by more than 0.02: 7 improved, 3 worsened.
Reading: a single self-trained model reaches the same external Dice as its teacher, the six-model ensemble (0.7952, HD95 7.36 against 7.26), i.e. it distils the ensemble into one network (one forward pass instead of six) but does not exceed it; adding it to the ensemble gives 0.7954. Internal improvement is not significant. The external trimmed gain (+0.46 points) is just under the +0.5 plan bar; the mean gain is +0.74 points. HD95, ASSD and recall improve and precision is unchanged (0.769 against 0.767). The gain cannot be separated from the ensemble's, since the labels come from it.

## 7. Experiments 1 and 2: ensemble-size curve and a paper-free ensemble (25 Nov 2026, no training)
All 127 non-empty equal-weight ensembles of the 7 existing models (`scripts/experiments/subset_curve.py`, Dice only, threshold 0.5), 63 internal and 72 external cases. Gain = 10%-trimmed mean paired Dice difference against the single baseline, averaged over all subsets of that size, excluding the transductive self-trained model.
| Ensemble size | Internal gain | External gain |
|---|---|---|
| 1 | +0.0003 | +0.0004 |
| 2 | +0.0026 | +0.0027 |
| 3 | +0.0033 | +0.0035 |
| 4 | +0.0036 | +0.0039 |
| 5 | +0.0038 | +0.0042 |
| 6 | +0.0040 | +0.0044 |
The curve rises quickly to about 3-4 models (about 85% of the final gain) and then flattens: each further model adds under 0.0003. Adding more models of this kind will not give a materially larger gain.
Paper-free ensemble (no transformer branch): the two plain nnU-Net models alone give +0.0015 internal and +0.0028 external (Dice 0.8561 and 0.7938), the same as an average pair from any mix (+0.0026 / +0.0027); the four-model PanSegNet-family ensemble gives +0.0039 / +0.0044. Plain nnU-Net single models already match the PanSegNet baseline (0.8543 and 0.7919 against 0.8505 and 0.7878). So the transformer branch is not needed for the result, but the largest gain needs four or more models; only two plain nnU-Net models exist, so a larger paper-free ensemble would need extra training.

## 8. Few-shot adaptation (completed 26 Nov 2026)
Baseline fine-tuned (100 epochs, learning rate 0.001) on 250 training plus 48 labelled external cases; three folds stratified by centre; every external case scored by the fold model that never trained on it (nnU-Net validation predictions, mirror TTA). Script `scripts/experiments/eval_fewshot.py`; per-case data `results/ensemble_arm_c/fewshot_percase.json`.
External against the baseline: Dice 0.7878 to 0.7964, trimmed +0.0088 [+0.0061, +0.0114], p < 0.001; HD95 10.07 to 9.37 (trimmed -0.20); ASSD 2.36 to 2.14; precision 0.767 to 0.786; recall 0.830 to 0.824 (slightly worse, p = 0.026). Per centre: NWU 0.808 to 0.819, AHN 0.790 to 0.795, MCA 0.762 to 0.771. 11 cases improved and 4 worsened by more than 0.02.
Internal (63 cases, mean of the three fold models): 0.8505 to 0.8504. Against the six-model ensemble the trimmed gain is +0.0042 (p = 0.022), mean Dice is nearly equal (0.7964 against 0.7952) and the ensemble has lower mean HD95. Meets the pre-set rule. Adaptation with external labels; one run per fold.

## 9. Learning curve (completed 26-27 Nov 2026)
PanSegNet on nested random subsets of 62 and 125 of the 250 training cases (seed 0 for the draw), same schedule; same 63 internal and 72 external cases. Script `scripts/experiments/eval_learning_curve.py`; data `results/ensemble_arm_c/learning_curve_percase.json`.
Mean Dice internal / external: 62 cases 0.815 / 0.763; 125 cases 0.838 / 0.775; 250 cases (two seeds) 0.851 / 0.789. Trimmed difference against the two 250-case runs: 125 cases -0.0108 internal, -0.0110 external; 62 cases -0.0230 and -0.0180. Performance is still rising at 250 cases. One draw per size, one seed each.
