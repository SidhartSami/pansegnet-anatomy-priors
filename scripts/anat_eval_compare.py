"""Option A step 4: paired comparison of the anatomical-prior model (Task211, pancreas = class 1) against the
nnU-Net 600-epoch baseline and PanSegNet on the same 63 fold-0 validation cases. Writes result_compare.json."""
import json

import numpy as np
from scipy.stats import wilcoxon

R = '/raid2/sidhart/pansegnet/nnunet_train/results/nnUNet/3d_fullres'
MODELS = {
    'anat_prior_nnunet600': f'{R}/Task211_PancreasT1MRI_AnatPrior/nnUNetTrainerV2_600ep__nnUNetPlansv2.1/fold_0',
    'nnunet600': f'{R}/Task210_PancreasT1MRI/nnUNetTrainerV2_600ep__nnUNetPlansv2.1/fold_0',
    'pansegnet600': f'{R}/Task210_PancreasT1MRI/nnTransUNetTrainerV2__nnUNetPlansv2.1/fold_0',
}


def load(folder):
    d = json.load(open(f'{folder}/validation_raw_postprocessed/summary.json'))
    return {c['reference'].split('/')[-1]: (c['1']['Dice'], c['1']['Hausdorff Distance 95']) for c in d['results']['all']}


data = {k: load(v) for k, v in MODELS.items()}
cases = sorted(set.intersection(*[set(v) for v in data.values()]))
arr = {k: np.array([data[k][c] for c in cases]) for k in data}
out = dict(n_cases=len(cases), models={}, paired={})
for k, a in arr.items():
    out['models'][k] = dict(dice=float(a[:, 0].mean()), dice_sd=float(a[:, 0].std(ddof=1)), hd95=float(np.nanmean(a[:, 1])))
for other in ('nnunet600', 'pansegnet600'):
    x, y = arr['anat_prior_nnunet600'][:, 0], arr[other][:, 0]
    out['paired'][f'anat_prior_vs_{other}'] = dict(mean_diff=float((x - y).mean()), wins=int((x > y).sum()),
                                                   losses=int((x < y).sum()), wilcoxon_p=float(wilcoxon(x, y).pvalue))
json.dump(out, open('/raid2/sidhart/pansegnet/anat_prior/result_compare.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
