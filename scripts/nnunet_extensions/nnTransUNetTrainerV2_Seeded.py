"""Baseline PanSegNet (nnTransUNetTrainerV2) with an explicit seed and NOTHING else changed. Used for the baseline seed repeat that measures run-to-run noise.
Seed from BASE_SEED (default 12345); the original baseline run was unseeded."""
import os
import random

import numpy as np
import torch

from nnunet.training.network_training.nnTransUNetTrainerV2 import nnTransUNetTrainerV2


class nnTransUNetTrainerV2_Seeded(nnTransUNetTrainerV2):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=True, stage=None,
                 unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data, deterministic, fp16)
        self.base_seed = int(os.environ.get('BASE_SEED', '12345'))
        random.seed(self.base_seed)
        np.random.seed(self.base_seed)
        torch.manual_seed(self.base_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.base_seed)
        self.print_to_log_file('SEEDED baseline: seed %d (no other change from nnTransUNetTrainerV2)' % self.base_seed)
