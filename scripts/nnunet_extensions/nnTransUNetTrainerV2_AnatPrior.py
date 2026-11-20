"""PanSegNet trainer for the anatomy-prior arm (arm B / E). NEW file: the historical trainers (nnTransUNetTrainerV2,
nnUNetTrainerV2, nnUNetTrainerV2_600ep) are NOT modified; this class only subclasses nnTransUNetTrainerV2.

Install: copy to PANSegNet/src/nnunet/training/network_training/ (and partial_label_loss.py to training/loss_functions/).
Run (NOT YET APPROVED, needs a smoke test first): nnUNet_train 3d_fullres nnTransUNetTrainerV2_AnatPrior 211 0
Requires <preprocessed task dir>/validity.json next to dataset.json (copied from the raw task folder).

Changes relative to nnTransUNetTrainerV2 (nothing else is changed):
  1. the loss is the partial-label (marginal) Dice+CE: organs flagged invalid for a case are merged into background for that case;
  2. forced-foreground sampling is restricted to class 1 (pancreas) by trimming 'class_locations' in place, so pancreas-centred
     patches are sampled exactly as in the baseline instead of being diluted over the organ classes;
  3. per-batch validity is read from the case keys carried in each batch (data_dict['keys']) by a transparent iterator tap.
"""
import json
import os
import random

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_pickle, maybe_mkdir_p

from nnunet.training.loss_functions.partial_label_loss import (PartialLabelDCandCE, class_names_from_dataset_json,
                                                               restrict_class_locations, validity_from_keys)
from nnunet.training.network_training.nnTransUNetTrainerV2 import nnTransUNetTrainerV2


class _ValidityTap:
    """Wraps the batch generator; sets the validity of the batch about to be used by the loss, yields the batch UNCHANGED."""

    def __init__(self, generator, trainer):
        self.generator = generator
        self.trainer = trainer

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self.generator)
        self.trainer._set_batch_validity(batch['keys'])
        return batch

    next = __next__


class nnTransUNetTrainerV2_AnatPrior(nnTransUNetTrainerV2):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=True, stage=None,
                 unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data,
                         deterministic, fp16)
        # the parent's initialize() wraps self.loss in MultipleOutputLoss2 (deep supervision), so replace it here
        # aux_dice_weight: the pancreas Dice term keeps its binary-baseline weight (1); organs add 0.5 x their mean Dice. A design choice to be approved
        # (None would average Dice uniformly over the 14 classes, i.e. weight the pancreas 1/14). Override with ANATPRIOR_AUX_DICE_WEIGHT.
        aux = os.environ.get('ANATPRIOR_AUX_DICE_WEIGHT', '0.5')
        self.loss = PartialLabelDCandCE(batch_dice=self.batch_dice, aux_dice_weight=None if aux.lower() == 'none' else float(aux))
        self._validity_json = None
        self._class_names = None
        # Reproducibility: the baseline (nnUNet_train, deterministic=False) used no fixed seed, so its initial weights cannot be reproduced; this run uses an explicit seed
        # (ANATPRIOR_SEED, default 12345) that is recorded. ANATPRIOR_SMOKE=1 runs 1 epoch of 20 iterations (+5 validation iterations) to smoke-test this very class.
        self.anat_seed = int(os.environ.get('ANATPRIOR_SEED', '12345'))
        random.seed(self.anat_seed)
        np.random.seed(self.anat_seed)
        torch.manual_seed(self.anat_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.anat_seed)
        self.anat_smoke = os.environ.get('ANATPRIOR_SMOKE') == '1'
        if self.anat_smoke:
            self.max_num_epochs, self.num_batches_per_epoch, self.num_val_batches_per_epoch = 1, 20, 5

    def initialize(self, training=True, force_load_plans=False):
        if self._validity_json is None:
            vpath = join(self.dataset_directory, 'validity.json')
            dpath = join(self.dataset_directory, 'dataset.json')
            if not (os.path.isfile(vpath) and os.path.isfile(dpath)):
                raise RuntimeError('validity.json and dataset.json must exist in %s' % self.dataset_directory)
            self._validity_json = json.load(open(vpath))
            self._class_names = class_names_from_dataset_json(json.load(open(dpath)))
            assert self._class_names[1] == 'pancreas'
        super().initialize(training, force_load_plans)
        if training:
            self._audit_after_initialize()

    def _audit_after_initialize(self):
        """Hard checks of the data access and sampling rules, plus a dump of the effective configuration (provenance)."""
        train, val = set(self.dataset_tr.keys()), set(self.dataset_val.keys())
        assert len(train) == 250 and len(val) == 63 and not (train & val), (len(train), len(val))
        assert not any(k.startswith(('AHN', 'MCA', 'NWU')) for k in train | val), 'external-centre case in the training or validation set'
        assert set(self._validity_json) >= (train | val)
        retained = {}
        for name, dl in (('train', self.dl_tr), ('val', self.dl_val)):
            sets = [tuple(sorted(int(k) for k, v in e['properties']['class_locations'].items() if len(v) > 0)) for e in dl._data.values()]
            retained[name] = {str(k): sets.count(k) for k in set(sets)}
        assert retained == {'train': {'(1,)': 250}, 'val': {'(1,)': 63}}, retained  # forced-foreground sampling is pancreas-only everywhere
        eff = dict(trainer=type(self).__name__, seed=self.anat_seed, smoke=self.anat_smoke, aux_dice_weight=self._partial_loss().aux_dice_weight,
                   batch_dice=bool(self.batch_dice), max_num_epochs=int(self.max_num_epochs), num_batches_per_epoch=int(self.num_batches_per_epoch),
                   num_val_batches_per_epoch=int(self.num_val_batches_per_epoch), initial_lr=float(self.initial_lr), weight_decay=float(self.weight_decay),
                   oversample_foreground_percent=float(self.oversample_foreground_percent), patch_size=[int(x) for x in self.patch_size],
                   batch_size=int(self.batch_size), num_classes=int(self.num_classes), class_names=self._class_names, n_train=len(train), n_val=len(val),
                   class_locations_retained=retained, dataset_directory=self.dataset_directory, output_folder=self.output_folder)
        maybe_mkdir_p(self.output_folder)
        with open(join(self.output_folder, 'anatprior_config_effective.json'), 'w') as f:
            json.dump(eff, f, indent=1)
        self.print_to_log_file('ANATPRIOR effective config: ' + json.dumps({k: v for k, v in eff.items() if k not in ('class_names', 'class_locations_retained')}))

    def _partial_loss(self):
        loss = self.loss.loss if hasattr(self.loss, 'loss') else self.loss  # unwrap MultipleOutputLoss2
        assert isinstance(loss, PartialLabelDCandCE)
        return loss

    def _set_batch_validity(self, keys):
        self._partial_loss().set_validity(validity_from_keys(list(keys), self._validity_json, self._class_names))

    def get_basic_generators(self):
        dl_tr, dl_val = super().get_basic_generators()
        # in place on the dicts the loaders already reference
        for dl, ds in ((dl_tr, self.dataset_tr), (dl_val, self.dataset_val)):
            assert dl._data is ds
            restrict_class_locations(ds, keep=(1,), load_pickle=load_pickle)
        return dl_tr, dl_val

    def run_iteration(self, data_generator, do_backprop=True, run_online_evaluation=False):
        self._partial_loss().phase = 'train' if do_backprop else 'val'
        return super().run_iteration(_ValidityTap(data_generator, self), do_backprop, run_online_evaluation)

    def on_epoch_end(self):
        # per-epoch components (train and validation, per resolution): total, CE, Dice loss, pancreas term and auxiliary term, logged SEPARATELY
        rec = dict(epoch=int(self.epoch), components=self._partial_loss().pop_components())
        with open(join(self.output_folder, 'loss_components.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + chr(10))
        return super().on_epoch_end()
