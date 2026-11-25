"""Experiment 4: few-shot adaptation. Fine-tunes the converged baseline (loaded with -pretrained_weights) on the original training cases PLUS 48 labelled external cases
(the held-out fold of 24 external cases is the nnU-Net validation set, never trained on). Everything else equals the baseline trainer EXCEPT: 100 epochs and initial learning rate 1e-3
(baseline 600 / 1e-2). Seed from FT_SEED (default 12345)."""
import os, random
import numpy as np, torch
from nnunet.training.network_training.nnTransUNetTrainerV2 import nnTransUNetTrainerV2


class nnTransUNetTrainerV2_FineTune(nnTransUNetTrainerV2):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=True, stage=None, unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data, deterministic, fp16)
        s = int(os.environ.get('FT_SEED', '12345'))
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
        self.max_num_epochs = 100
        self.initial_lr = 1e-3
        self.print_to_log_file('FINETUNE: 100 epochs, lr 1e-3, seed %d' % s)
