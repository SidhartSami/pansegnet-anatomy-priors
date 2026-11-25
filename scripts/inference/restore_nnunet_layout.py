"""Rebuild an nnU-Net v1 results folder from a released .pt file so that `nnUNet_predict` can use it.
Usage: python restore_nnunet_layout.py --weights pansegnet_baseline_fold0.pt --metadata nnunet_metadata.zip --name pansegnet_baseline_fold0 --results ./results
Then:  RESULTS_FOLDER=./results nnUNet_predict -i IMAGES -o OUT -t Task210_PancreasT1MRI -m 3d_fullres -f 0 -tr <Trainer> -chk model_final_checkpoint --save_npz
(the trainer class name is printed by this script)."""
import argparse, os, zipfile
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True); ap.add_argument('--metadata', required=True); ap.add_argument('--name', required=True); ap.add_argument('--results', required=True)
a = ap.parse_args()
with zipfile.ZipFile(a.metadata) as z:
    members = [m for m in z.namelist() if m.startswith(a.name + '/')]
    assert members, f'{a.name} not found in {a.metadata}'
    for m in members:
        dest = os.path.join(a.results, m[len(a.name) + 1:])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'wb') as f:
            f.write(z.read(m))
ck = torch.load(a.weights, map_location='cpu')
fold = [os.path.dirname(os.path.join(a.results, m[len(a.name) + 1:])) for m in members if m.endswith('.model.pkl')][0]
torch.save({'state_dict': ck['state_dict'], 'epoch': ck.get('epoch'), 'plot_stuff': ([], [], [], [])},  # plot_stuff: nnU-Net v1 reads it even for inference
os.path.join(fold, 'model_final_checkpoint.model'))
parts = os.path.normpath(fold).split(os.sep)
print('restored into', fold)
print('task folder:', parts[-3], '| trainer folder:', parts[-2])
