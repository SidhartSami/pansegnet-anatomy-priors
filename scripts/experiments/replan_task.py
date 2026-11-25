"""Re-preprocess a task with Task210's plans verbatim (patch, spacing, pooling), so the only difference from the baseline is the training data. Usage: python replan_task.py <TaskNNN_name>"""
import pickle, shutil, os, sys
import numpy as np
from batchgenerators.utilities.file_and_folder_operations import join
from nnunet.experiment_planning.experiment_planner_baseline_3DUNet_v21 import ExperimentPlanner3D_v21
from nnunet.paths import preprocessing_output_dir, nnUNet_cropped_data

P = preprocessing_output_dir
task = sys.argv[1]
a = pickle.load(open(f'{P}/Task210_PancreasT1MRI/nnUNetPlansv2.1_plans_3D.pkl', 'rb'))
shutil.rmtree(f'{P}/{task}/nnUNetData_plans_v2.1_stage0', ignore_errors=True)
for f in os.listdir(f'{P}/{task}'):
    if f.endswith('_plans_3D.pkl'):
        os.remove(f'{P}/{task}/{f}')
pl = ExperimentPlanner3D_v21(join(nnUNet_cropped_data, task), join(P, task))
pl.plans = a
pl.plans_per_stage = a['plans_per_stage']
pl.plans_fname = join(P, task, 'nnUNetPlansv2.1_plans_3D.pkl')
pl.save_my_plans()
pl.run_preprocessing(6)
b = pickle.load(open(pl.plans_fname, 'rb'))['plans_per_stage'][0]
for k in ('patch_size', 'batch_size', 'current_spacing', 'pool_op_kernel_sizes', 'conv_kernel_sizes'):
    print(k, bool(np.all(np.array(a['plans_per_stage'][0][k], dtype=object) == np.array(b[k], dtype=object))))
print('REPLAN_DONE')
