"""Extract verified axial panels from the study's archived predictions."""
import json
import pickle
from pathlib import Path
import numpy as np
import SimpleITK as sitk

ROOT = Path("/raid2/sidhart/pansegnet")
MODELS = ("panseg", "base_s2", "domrand", "anatB", "nnunet1000", "nnunet600")
FINE = ROOT / "runs_results/ft216/nnUNet/3d_fullres/Task216_PancreasT1MRI_ExtGT/nnTransUNetTrainerV2_FineTune__nnUNetPlansv2.1"
folds = json.loads((ROOT / "ft_ext_folds.json").read_text())
fs = json.loads((ROOT / "ens/ft_percase.json").read_text())["ext"]
ens = json.loads((ROOT / "ens/v3_ext_percase.json").read_text())["E6_all"]
cases = ("MCA_0012", "AHN_0001", "NWU_0004")
arrays = {}
metadata = {}

def dice(first, second):
    return 2 * np.count_nonzero(first & second) / (first.sum() + second.sum())

for case in cases:
    centre = case[:3]
    fold, = (i for i, subjects in enumerate(folds) if case in subjects)
    truth = sitk.ReadImage(str(FINE / "gt_niftis" / f"{case}.nii.gz"))
    fine = sitk.ReadImage(str(FINE / f"fold_{fold}/validation_raw/{case}.nii.gz"))
    for subject in (fine,):
        assert subject.GetSize() == truth.GetSize(), case
        for a, b in ((subject.GetSpacing(), truth.GetSpacing()), (subject.GetOrigin(), truth.GetOrigin()), (subject.GetDirection(), truth.GetDirection())):
            assert np.allclose(a, b, atol=1e-4), (case, a, b)
    gt = sitk.GetArrayFromImage(truth) > 0
    pred = sitk.GetArrayFromImage(fine) > 0
    total = np.zeros(gt.shape, dtype=np.float32)
    for name in MODELS:
        model = ROOT / "ens/ext" / name / centre
        with (model / f"{case}.pkl").open("rb") as fh:
            bounds = pickle.load(fh)["crop_bbox"]
        with np.load(model / f"{case}.npz") as data:
            total[tuple(slice(int(a), int(b)) for a, b in bounds)] += data["softmax"][1].astype(np.float32)
    previous = total / len(MODELS) > 0.5
    scores = (dice(previous, gt), dice(pred, gt))
    assert np.allclose(scores, (ens[case]["dice"], fs[case]["dice"]), atol=2e-5, rtol=0), (case, scores, ens[case]["dice"], fs[case]["dice"])
    dims = (1, 2)
    area = gt.sum(axis=dims)
    eligible = np.flatnonzero(area >= .4*area.max())
    prev2d = 2*(previous & gt).sum(axis=dims)[eligible]/(previous.sum(axis=dims)[eligible] + area[eligible])
    fine2d = 2*(pred & gt).sum(axis=dims)[eligible]/(pred.sum(axis=dims)[eligible] + area[eligible])
    axis = int(eligible[np.argmax(np.sign(scores[1]-scores[0])*(fine2d-prev2d))])
    ij = np.argwhere(gt[axis] | previous[axis] | pred[axis])
    low, high = np.min(ij, axis=0), np.max(ij, axis=0) + 1
    size = int(max(np.max(high-low) + 28, 108))
    a, b = np.maximum((low + high - size) // 2, 0)
    c, d = min(a + size, gt.shape[1]), min(b + size, gt.shape[2])
    a, b = max(c-size, 0), max(d-size, 0)
    win = np.s_[a:c,b:d]
    for name, values in (("expert", gt[axis]), ("ensemble", previous[axis]), ("fewshot", pred[axis])):
        arrays[f"{case}_{name}"] = values[win]
    metadata[case] = dict(fold=fold, slice=axis, region=[int(a), int(c), int(b), int(d)], shape=list(gt.shape), spacing=list(truth.GetSpacing()), origin=list(truth.GetOrigin()), direction=list(truth.GetDirection()), ensemble=scores[0], fewshot=scores[1])
    print(case, metadata[case], flush=True)

np.savez_compressed(ROOT / "fewshot_qualitative_export.npz", metadata=json.dumps(metadata), **arrays)
