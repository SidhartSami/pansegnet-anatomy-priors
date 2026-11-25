# Arm B / E loss: exact definition (auxiliary Dice weight 0.5, approved 20 Nov 2026)

Implementation: `scripts/nnunet_extensions/partial_label_loss.py` (class `PartialLabelDCandCE`), used by `nnTransUNetTrainerV2_AnatPrior`. Tests: `tests/test_partial_loss.py`.
The weight 0.5 was fixed in advance by the supervisor-user. It must NOT be tuned with the external NWU / AHN / MCA cohort. Any later change needs a new approval and an
internal-validation-only justification.

## Notation
Batch of B samples, C = 15 classes (0 background, 1 pancreas, 2..14 organs). `p = softmax(logits)`. `y` the label map (organ classes written as 0 where the organ failed QC).
`M_b` = set of organ classes invalid for sample b (from validity.json); `V_b` = valid organ classes of sample b (classes >= 2 not in M_b). smooth s = 1e-5. lambda = 0.5.

## Cross-entropy (marginal over invalid organs), mean over all voxels of the batch
For voxel v of sample b: nll(v) = -log p_{y(v)}(v) if y(v) > 0, and nll(v) = -log( p_0(v) + sum_{m in M_b} p_m(v) ) if y(v) = 0.
CE = mean_v nll(v). Moving probability between background and an invalid organ costs nothing; the pancreas and valid-organ voxels are scored exactly as in nnU-Net.

## Dice (per-sample mode: the real baseline setting, batch_dice = False)
For sample b and class c: dc_{b,c} = (2 TP + s) / (2 TP + FP + FN + s + 1e-8), with TP, FP, FN summed over the voxels of sample b (same as nnU-Net's SoftDiceLoss, do_bg False).
- Pancreas Dice: d_panc = mean over the B samples of dc_{b,1}.
- Organ Dice: d_org = ( sum_b sum_{c in V_b} dc_{b,c} ) / ( sum_b |V_b| ); if no valid (sample, organ) pair exists, d_org = 0.
- Dice loss = -( d_panc + lambda * d_org ).
Normalisation: none beyond the two means above. The pancreas term has weight exactly 1, as the Dice term of the binary baseline (a single foreground class), so
-d_panc is the baseline's Dice loss. The auxiliary term -lambda*d_org is an average over the valid organ pairs, so a sample with an invalid organ simply contributes fewer
pairs; an invalid pair never contributes a gradient to that organ's Dice.
(Uniform averaging, `aux_dice_weight = None`, would instead average dc over all valid foreground classes, giving the pancreas only 1/14 of the Dice term; it is kept for the
equality-to-nnU-Net tests only.)

## Total
loss = sum over deep-supervision outputs i of w_i * ( CE_i + Dice loss_i ), with nnU-Net's deep-supervision weights (1/2^i, the lowest resolution dropped, normalised to sum 1).
With every organ invalid the loss equals the baseline binary Dice+CE exactly (tested); with no invalid organ and `aux_dice_weight = None` it equals nnU-Net's DC_and_CE_loss
(tested to 1e-5 in unit tests and to 7e-7 on real network outputs in the smoke test).

## Logging (components are reported separately)
Each epoch, `loss_components.jsonl` in the run folder holds, for the training and the validation phase and for each resolution: the mean total, CE, Dice loss,
the pancreas term (-d_panc), the auxiliary term (-lambda*d_org), and the underlying pancreas Dice and organ Dice. Unit-tested: Dice loss = pancreas term + auxiliary term and
total = CE + Dice loss exactly; accumulators reset every epoch.
