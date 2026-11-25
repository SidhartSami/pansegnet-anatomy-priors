"""Export compact release artefacts from nnU-Net v1 checkpoints (run on the training machine).
For every model: <name>.pt (state_dict only, fp32, no optimiser state), a metadata zip with the small files nnU-Net needs next to a checkpoint
(plans.pkl and model_final_checkpoint.model.pkl) and a manifest with SHA-256 hashes. Paths are given on the command line as name=checkpoint pairs."""
import hashlib, json, os, sys, zipfile
import torch

out = sys.argv[1]
pairs = [a.split('=', 1) for a in sys.argv[2:]]
os.makedirs(out, exist_ok=True)
manifest = {}
with zipfile.ZipFile(f'{out}/nnunet_metadata.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for name, ckpt in pairs:
        c = torch.load(ckpt, map_location='cpu')
        sd = c['state_dict']
        pt = f'{out}/{name}.pt'
        torch.save({'state_dict': sd, 'epoch': c.get('epoch'), 'source_checkpoint': os.path.basename(ckpt)}, pt)
        fold = os.path.dirname(ckpt)
        model_dir = os.path.dirname(fold)
        rel = os.path.relpath(model_dir, os.path.commonpath([model_dir, os.environ['RESULTS_FOLDER']]))
        rel = rel[rel.index('nnUNet'):] if 'nnUNet' in rel else rel
        z.write(f'{model_dir}/plans.pkl', f'{name}/{rel}/plans.pkl')
        z.write(f'{ckpt}.pkl', f'{name}/{rel}/fold_0/model_final_checkpoint.model.pkl')
        manifest[name] = dict(file=f'{name}.pt', bytes=os.path.getsize(pt), sha256=hashlib.sha256(open(pt, 'rb').read()).hexdigest(),
                              n_parameters=int(sum(v.numel() for v in sd.values())), nnunet_relative_dir=rel)
json.dump(manifest, open(f'{out}/manifest.json', 'w'), indent=1)
print(json.dumps(manifest, indent=1))
