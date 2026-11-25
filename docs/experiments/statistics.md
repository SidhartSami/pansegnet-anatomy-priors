# Statistical procedure and its limits

Written 20 Nov 2026 after the F2 analysis (the project log 7d). Nothing here changes an observed Dice score. The per-case results
(`results/external/*.csv`, `results/ablation_percase.csv`, the fold-0 summaries) are preserved exactly as produced.

## 1. What was unreliable

The Phase 2 report (`results/external_stats_report.txt`, the project log 7c) gave 95% intervals from a percentile bootstrap of the MEAN of per-case
Dice (and of paired differences). **Those intervals must not be used for inferential conclusions.** The report is kept unchanged for the record.

Evidence (`results/f2/power_analysis_report.txt`, 72 paired cases, simulation with the empirical noise of the three baseline pairs):
- Paired differences are strongly skewed and heavy-tailed: skew about -5, excess kurtosis about +36 for PanSegNet vs nnU-Net; the 5 largest cases carry
  87-91% of the variance; ordinary SD 2.5-3.1 against a robust SD (MAD) of about 1.
- At a true difference of exactly 0 the percentile-bootstrap interval excluded 0 in 14-19% of simulations (nominal 5%), almost entirely in the lower tail.
  Bootstrap-t (15-21%), the paired t-test (13-14%) and a sign-flip test of the mean (14%) were equally miscalibrated.
- Better-calibrated intervals are visibly wider. Example, PanSegNet 600 on NWU, mean Dice 80.80: reported percentile interval [76.4, 83.6]; BCa interval [73.0, 83.1].
  Pooled PanSegNet 600 minus nnU-Net 1000: reported [-1.06, +0.07]; BCa [-1.45, -0.02].
- Consequence for earlier statements: "no detectable difference between PanSegNet and nnU-Net" is supported for the typical case (section 3) but was stated with intervals that
  were too narrow for the mean.

## 2. Procedure adopted (primary)

- Estimand: the 10%-trimmed mean of the paired per-case differences (drop the lowest 10% and highest 10% of the 72 differences, average the rest).
- Interval: percentile bootstrap of the trimmed mean (10,000 resamples of cases, seed 0). Test: sign-flip permutation test on the trimmed mean (20,000 sign patterns).
- Trimming fraction fixed in advance at 10%; not tuned.
- Secondary, always reported with it: median difference and Wilcoxon signed-rank test; plain mean difference with a BCa interval (labelled as unreliable-prone);
  the number of cases better and worse by more than 2 Dice points; per-centre results; HD95 and worst-decile behaviour.
- Implementation: `scripts/external_stats_trimmed.py` (output `results/external_stats_trimmed_report.txt`), `scripts/power_analysis.py`, `scripts/trimmed_mean_calibration.py`.

## 3. Calibration (simulation, n = 72, noise resampled from PanSegNet600 - nnU-Net600 differences re-centred on the estimand; 300 simulations per cell)

| Procedure | False positives at true difference 0 | Power at true +0.5 | Power at +1.0 |
|---|---|---|---|
| Plain mean, percentile bootstrap | 19% | 39% | 70% |
| Plain mean, bootstrap-t | 21% | 38% | 49% |
| Plain mean, paired t | 14% | 41% | 72% |
| Plain mean, sign-flip | 14% | 45% | 74% |
| Median, Wilcoxon | 4% | 97% | 100% |
| **10%-trimmed mean, percentile bootstrap** | **6%** | **93%** | **100%** |
| **10%-trimmed mean, sign-flip** | **4%** | **97%** | **100%** |

(The plain-mean "power" is inflated by its false-positive rate and should not be read as sensitivity.) Restated Phase 2 comparisons are in
`results/external_stats_trimmed_report.txt`: pooled, PanSegNet 600 minus nnU-Net 600 = -0.02 [-0.27, +0.23] (sign-flip p = 0.87); minus nnU-Net 1000 = -0.14 [-0.40, +0.08]
(p = 0.22); nnU-Net 600 minus 1000 = -0.15 [-0.34, +0.04] (p = 0.10).

## 4. Two different scientific outcomes (do not conflate them)

1. A **typical-case improvement**: most cases get a little better; visible as a shift of the trimmed mean and the median, with many cases improved. This is a general accuracy gain
   and the primary endpoint tests exactly this.
2. A **mean improvement driven by a few difficult cases**: the typical case is unchanged but a handful of failures are rescued (or created). It moves the mean, not the trimmed mean
   or the median. It is a robustness or failure-rate effect, it rests on very few observations (here 3-5 cases carry about 90% of the variance), and it cannot be tested reliably with
   72 cases.
A result is reported as (1), (2), both, or neither, with the evidence (trimmed mean, median, mean, counts of cases better/worse by more than 2 points, worst-decile Dice). A claim of
"better" in the primary sense requires (1). An effect of type (2) is reported as exploratory.

## 5. Limitations of the trimmed-mean procedure

- The trimmed mean is not the arithmetic average a clinician would compute; it hides exactly the cases that matter for failure analysis. Hence the mandatory tail reporting above.
- The calibration comes from a simulation whose noise was taken from differences between near-identical architectures trained on the same data. A different training method (for example
  synthetic augmentation) may change the shape of the difference distribution, so the false-positive and power figures are estimates, not guarantees.
- Cases are assumed independent and exchangeable; patient-level IDs are unknown (repeat scans would shrink the effective sample size). Centre clustering of the differences was weak
  (ICC 0.004-0.06) but is estimated from only 3 centres.
- The sign-flip test assumes a symmetric null distribution; the simulated size of 4-6% is close to but not exactly 5%.
- Power figures assume a uniform shift of every case; real effects are heterogeneous (often larger at the worst centre, MCA), which this procedure does not model.
- Per-centre tests (n = 17-30) are much weaker; a Holm correction over multiple comparisons lowers power further and was not simulated for the trimmed mean.
- Percentile bootstrap intervals for the trimmed mean are themselves approximate at n = 72.
