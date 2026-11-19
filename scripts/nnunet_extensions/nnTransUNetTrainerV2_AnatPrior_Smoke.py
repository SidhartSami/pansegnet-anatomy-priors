"""20-iteration SMOKE variant of the anatomy-prior trainer (arm B). NEW file; nnTransUNetTrainerV2_AnatPrior is not modified.
Runs 1 epoch of 20 training iterations and 5 validation iterations, logs the batch composition and probes the partial-label loss against nnU-Net's standard
DC_and_CE_loss on the very same network outputs (the standard loss treats an invalid organ as background, the partial loss must not). It is NOT a training run.
Config via F3_CONFIG is not used here; the output folder and the number of iterations are fixed below."""
import json

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p

from nnunet.training.loss_functions.dice_loss import DC_and_CE_loss
from nnunet.training.loss_functions.partial_label_loss import PartialLabelDCandCE
from nnunet.training.network_training.nnTransUNetTrainerV2_AnatPrior import nnTransUNetTrainerV2_AnatPrior
from nnunet.training.network_training.nnTransUNetTrainerV2_F3 import BatchLogTap


class LossProbe(PartialLabelDCandCE):
    """Subclass (so the parent trainer's isinstance check still holds) that records, for every call, the partial loss and the standard loss."""

    def __init__(self, batch_dice=False, aux_dice_weight=None):
        super().__init__(batch_dice=batch_dice, aux_dice_weight=aux_dice_weight)
        self.uniform = PartialLabelDCandCE(batch_dice=batch_dice, aux_dice_weight=None)  # same loss without the auxiliary weighting: must equal nnU-Net's loss when nothing is invalid
        self.records = []
        self.base = DC_and_CE_loss({'batch_dice': batch_dice, 'smooth': 1e-5, 'do_bg': False}, {})

    def forward(self, x, y):
        t = self.terms(x, y)
        with torch.no_grad():
            v = self.validity if self.validity is not None else torch.ones(x.shape[0], x.shape[1], dtype=torch.bool)
            n_invalid = int((~v).sum())
            base = float(self.base(x.detach().float(), y.detach().float()))
            self.uniform.set_validity(self.validity)
            uni = float(self.uniform.terms(x.detach(), y.detach())['total'])
            self.records.append(dict(partial=float(t['total']), partial_uniform=uni, standard=base, n_invalid_pairs=n_invalid, shape=list(x.shape)[2:],
                                     pancreas_dice_term=float(t['dice_per_class'][1])))
        return t['total']


class nnTransUNetTrainerV2_AnatPrior_Smoke(nnTransUNetTrainerV2_AnatPrior):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=True, stage=None,
                 unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data, deterministic, fp16)
        self.max_num_epochs = 1
        self.num_batches_per_epoch = 20
        self.num_val_batches_per_epoch = 5
        self.loss = LossProbe(batch_dice=self.batch_dice, aux_dice_weight=self.loss.aux_dice_weight)  # replaces the PartialLabelDCandCE set by the parent (before it is wrapped for deep supervision)
        self._tap_state = {}

    def initialize(self, training=True, force_load_plans=False):
        super().initialize(training, force_load_plans)
        maybe_mkdir_p(self.output_folder)
        self._batch_log = join(self.output_folder, 'batch_composition.jsonl')
        # direct evidence for the pancreas-centred sampling: which classes remain in the loaders' class_locations (must be [1] for every case)
        retained = {}
        for name, dl in (('train', self.dl_tr), ('val', self.dl_val)):
            sets = [tuple(sorted(int(k) for k, v in e['properties']['class_locations'].items() if len(v) > 0)) for e in dl._data.values()]
            retained[name] = {str(k): sets.count(k) for k in set(sets)}
        with open(join(self.output_folder, 'sampling_check.json'), 'w') as f:
            json.dump(retained, f)

    def run_iteration(self, data_generator, do_backprop=True, run_online_evaluation=False):
        tap = BatchLogTap(data_generator, self._batch_log, 'train' if do_backprop else 'val', 1000, self._tap_state)
        return super().run_iteration(tap, do_backprop, run_online_evaluation)

    def on_epoch_end(self):
        probe = self._partial_loss()
        with open(join(self.output_folder, 'loss_probe.json'), 'w') as f:
            json.dump(probe.records, f)
        return super().on_epoch_end()
