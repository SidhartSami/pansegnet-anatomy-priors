"""Plain nnU-Net baseline with the same 600-epoch schedule as PanSegNet (nnTransUNetTrainerV2).

Install: copy into PANSegNet/src/nnunet/training/network_training/ (nnU-Net v1 finds trainers by class name).
Train:   nnUNet_train 3d_fullres nnUNetTrainerV2_600ep <TASK_ID> 0
"""
from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2


class nnUNetTrainerV2_600ep(nnUNetTrainerV2):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=True, stage=None,
                 unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data,
                         deterministic, fp16)
        self.max_num_epochs = 600
