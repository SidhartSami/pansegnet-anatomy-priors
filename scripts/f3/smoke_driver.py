"""Run ONE smoke trainer (20 training iterations) exactly the way nnUNet_train sets a trainer up, but without the final validation and without any
long run. Writes smoke_report.json (timings, peak GPU memory, files produced). Results go to a SEPARATE results folder, never the historical one.
Usage: python smoke_driver.py <trainer_name> <task_name> <results_folder> [f3_config.json]
Environment: train_env.sh sourced; CUDA_VISIBLE_DEVICES set to an idle GPU by the caller."""
import json
import os
import sys
import time

trainer_name, task, results = sys.argv[1], sys.argv[2], sys.argv[3]
if len(sys.argv) > 4:
    os.environ['F3_CONFIG'] = sys.argv[4]
os.environ['RESULTS_FOLDER'] = results  # must be set before nnunet.paths is imported
os.makedirs(results, exist_ok=True)
import torch

from nnunet.run.default_configuration import get_default_configuration

plans_file, output_folder_name, dataset_directory, batch_dice, stage, trainer_class = get_default_configuration(
    '3d_fullres', task, trainer_name, 'nnUNetPlansv2.1')
assert trainer_class is not None, 'trainer class not found'
t0 = time.time()
trainer = trainer_class(plans_file, 0, output_folder=output_folder_name, dataset_directory=dataset_directory, batch_dice=batch_dice,
                        stage=stage, unpack_data=True, deterministic=False, fp16=False)
trainer.initialize(True)
t_init = time.time() - t0
if os.environ.get('SMOKE_INIT_ONLY'):  # verify the initial weights only (no training): used to show that the F3 arms start from identical weights
    import hashlib
    h = hashlib.md5()
    for n, prm in sorted(trainer.network.state_dict().items()):
        h.update(prm.detach().cpu().numpy().tobytes())
    print('INIT_HASH', h.hexdigest(), 'pool entries', len(trainer.dl_tr.list_of_keys))
    print('SMOKE_DONE')
    sys.exit(0)
t1 = time.time()
trainer.run_training()
t_train = time.time() - t1
out = trainer.output_folder
rep = dict(trainer=trainer_name, task=task, output_folder=out, init_seconds=round(t_init, 1), train_seconds=round(t_train, 1),
           peak_gpu_mem_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None,
           files=sorted(os.listdir(out)), final_checkpoint_exists=os.path.isfile(os.path.join(out, 'model_final_checkpoint.model')),
           max_num_epochs=trainer.max_num_epochs, num_batches_per_epoch=trainer.num_batches_per_epoch, num_classes=trainer.num_classes,
           patch_size=[int(x) for x in trainer.patch_size], batch_size=int(trainer.batch_size))
json.dump(rep, open(os.path.join(out, 'smoke_report.json'), 'w'), indent=1)
print(json.dumps(rep, indent=1))
print('SMOKE_DONE')
