# F3 results: short synthetic-data feasibility runs (completed 20 Nov 2026)

F3 is a FEASIBILITY test on INTERNAL validation data, not evidence of efficacy or of external generalisation (the external NWU / AHN / MCA cohort was not touched).
Specification: `the synthetic-data specification`. Per-run data: `results/f3_runs/`. One seed per run; seed-to-seed variance is unmeasured.

## 1. What was run

Four sequential 100-epoch x 250-iteration PanSegNet runs (batch 2, per-epoch validation on the real fold-0 validation cases, seed 12345, identical initial weights, same trainer class,
fixed 4-draw libraries of 1,000 synthetic volumes built from the 250 fold-0 training cases). Supervisor: `scripts/f3/f3_supervisor.py` (one server-side tmux session, runs sequentially, GPU 1
only, idle-GPU check before each run, 4 h limit per run, abort conditions, no restarts). No run was aborted, failed or restarted. The libraries and configurations were verified unchanged
before every run and at the end (`provenance.json`, MD5 of manifests and configs).

| Run | Training data | Start (UTC, 19-20 Nov) | End | Wall time |
|---|---|---|---|---|
| F3-1 real-only | 250 real training cases | 23:56:54 | 02:21:19 | 2.41 h |
| F3-2 synthetic-only v1 | 1,000 v1 library volumes | 02:21:19 | 04:44:44 | 2.39 h |
| F3-3 synthetic-only v2.1 | 1,000 v2.1 library volumes | 04:44:45 | 07:07:40 | 2.38 h |
| F3-4 mixed, p = 0.5 | real + v2.1 (renderer chosen by the pre-specified rule: v2.1 0.337 vs v1 0.256) | 07:07:40 | 09:32:35 | 2.42 h |

Chain total 9.6 h. Checkpoints (final epoch): `/raid2/sidhart/pansegnet/f3_results/<arm>/nnUNet/3d_fullres/Task210_PancreasT1MRI/nnTransUNetTrainerV2_F3__nnUNetPlansv2.1/fold_0/model_final_checkpoint.model`.

## 2. Results on the 63 real fold-0 validation cases (final epoch, mirror TTA, no checkpoint selection)

| Arm | Mean Dice | Median Dice | HD95 mean (median) mm | ASSD mean mm | Cases >= 0.5 / >= 0.8 | Worst 6 cases (mean Dice) | MCF / NYU Dice |
|---|---|---|---|---|---|---|---|
| real-only | **0.8415** | 0.870 | 6.48 (4.49) | 1.47 | 62 / 47 | 0.659 | 0.844 / 0.838 |
| synthetic-only v1 | 0.2559 | 0.272 | 75.20 (64.55) | 26.18 | 7 / 0 | 0.000 | 0.255 / 0.258 |
| synthetic-only v2.1 | 0.3374 | 0.345 | 47.35 (40.83) | 16.98 | 17 / 0 | 0.000 | 0.329 / 0.350 |
| mixed (v2.1, p = 0.5) | 0.8339 | 0.847 | 10.53 (4.76) | 1.87 | 63 / 47 | 0.683 | 0.835 / 0.832 |

Paired comparison with real-only (same 63 cases; procedure of `docs/experiments/statistics.md`):
- mixed minus real: mean -0.0075; 10%-trimmed mean -0.0082 [-0.0130, -0.0036], sign-flip p = 0.0006; median -0.0098 (Wilcoxon p = 0.0006). Mixed is better by more than 2 Dice points in 6 cases and worse in 12;
  better by more than 5 points in 3 and worse in 5. HD95: mean +4.05 mm, median +0.17 mm (6 cases worse by more than 5 mm, 1 better): the HD95 difference is a tail effect. The two hardest MCF cases improved
  (MCF_0034 0.699 to 0.808, MCF_0102 0.482 to 0.580) and the worst-6 mean rose (0.659 to 0.683), while MCF_0019 fell (0.871 to 0.735).
- synthetic-only minus real: -0.504 (v2.1) and -0.586 (v1), worse in all 63 cases.
The interval for mixed-minus-real reflects case-level sampling only; seed-to-seed variance was not measured, so a typical-case loss of under one Dice point cannot be separated from run-to-run noise with one seed.

## 3. Convergence, stability and cost

| Arm | Online Dice first >= 0.5 / 0.7 / 0.8 (epoch) | Final online Dice | Best online (epoch) | Mean (SD) of last 10 epochs | Largest 1-epoch drop | Final train loss | Final validation loss |
|---|---|---|---|---|---|---|---|
| real-only | 3 / 14 / 29 | 0.860 | 0.860 (99) | 0.847 (0.008) | -0.044 | -0.849 | -0.823 |
| synthetic-only v1 | never / never / never | 0.384 | 0.387 (60) | 0.331 (0.036) | -0.097 | -0.952 | -0.206 |
| synthetic-only v2.1 | 68 / never / never | 0.392 | 0.509 (68) | 0.394 (0.037) | -0.228 | -0.923 | -0.247 |
| mixed | 4 / 14 / 43 | 0.847 | 0.851 (87) | 0.841 (0.007) | -0.053 | -0.861 | -0.813 |

Learning curves: `results/f3_runs/f3_learning_curves.png`.
- Synthetic-only runs fit the synthetic data better than the real-only run fits real data (training loss -0.95 / -0.92 against -0.85) but their loss and Dice on REAL validation patches stay flat and noisy
  (validation loss -0.04 to -0.4, online Dice 0.2-0.5, SD of the last 10 epochs 0.036-0.037 against 0.007-0.008): a large, persistent synthetic-to-real gap, not slow convergence. The single 0.509 of v2.1
  at epoch 68 was a transient (final epoch 0.392; final-epoch checkpoints were evaluated).
- Mixed training converges more slowly than real-only (online Dice 0.8 at epoch 43 against 29) and ends about 1.3 points lower in online Dice (0.847 against 0.860).
- No non-finite loss, no divergence and no crash in any run.
- Runtime: median 81.4-82.2 s per epoch in every arm (95th percentile 82.1-82.6 s, maximum 86.5 s): reading the fp16 synthetic library costs nothing measurable. Each run 2.38-2.42 h including the final validation.
- GPU memory by nvidia-smi sampling every 30 s: peak 6.46-6.66 GB per run, mean utilisation 92-94% (after the first 10 minutes). The 11.9-12.1 GB seen in the 20-iteration smoke tests (torch peak allocated) was NOT
  reproduced during full runs; it probably reflected cuDNN autotuning workspaces in the first iterations. My earlier statement that PanSegNet needs about 12 GB is therefore corrected to about 6.5 GB at steady state.

## 4. Compliance checks (from the logged batches of each run)
Real-only: 0% synthetic samples. Synthetic-only: 100%. Mixed: 48.0% synthetic of 600 logged samples (target 50%). All base cases in all runs are fold-0 TRAINING cases (223-231 distinct cases per
600-sample log); none from the validation list; none from NWU, AHN or MCA; validation batches were 100% real validation cases; pancreas present in 99.7-100% of sampled patches. The historical results
folders were not touched (three trainer folders unchanged); all F3 output is under `f3_results/<arm>` and `f3_runs/<arm>`.

## 5. Decision rules (pre-specified in the synthetic-data specification section 6) applied
1. Pipeline check: real-only mean Dice 0.8415 >= 0.80: passed.
2. GO for arm D requires the best synthetic-only Dice >= 0.60 AND mixed not worse than real-only by more than 0.005: best synthetic-only 0.337; mixed -0.0076: BOTH conditions failed.
3. Mixed-only plan (best synthetic-only 0.40-0.60): not met (0.337).
4. NO-GO (best synthetic-only below 0.40): MET.
Outcome by the pre-specified rules: **NO-GO for arms D and E as specified** (these two parametric renderers, fixed 4-draw libraries, 100-epoch schedule).

## 6. Interpretation and limits
- Synthetic images from either renderer do not let a network learn the real task (Dice 0.26-0.34 on real validation cases), so the synthetic-to-real gap is large for these renderers.
- Mixing in synthetic images as half of the training stream did not improve internal performance; it cost about 0.8 Dice points in the typical case, +4 mm mean HD95 through a few cases, and about 14 more epochs
  to reach 0.8 online Dice. There is a weak, exploratory sign of benefit in the hardest cases (worst-6 mean 0.683 against 0.659, two hard MCF cases improved), but with one seed and 63 cases it is not evidence.
- The external-generalisation question, which motivated the generative arm, was NOT tested (the external cohort was not touched). Internal validation cannot show a benefit on unseen centres, but it also
  shows no internal benefit to trade against the cost.
- Lessons on proxies: the F1 realism statistics ranked v2.1 above v1, as did the synthetic-only transfer here; the F2 recognition check ranked v1 far above v2.1, the opposite of the transfer result. F2 recognition
  by a network trained on real images was therefore a poor predictor of usefulness for training; with two renderers this is suggestive only.
- What this does NOT show: that no generative approach can help (only that these hand-built parametric renderers with 4 draws per case did not), anything about a full 600-epoch schedule, anything about on-the-fly
  generation with more diversity, or anything about learned generators.
- Limits of F3: one seed per arm (seed variance unmeasured), 100 epochs, 4 draws per case, internal validation only, PanSegNet only.
