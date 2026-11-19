"""F3 feasibility trainer: ONE class for all four F3 arms (real-only, synthetic-only v1, synthetic-only v2.1, mixed), so that the arms differ only in the
data the training loader draws from. NEW file; the historical trainers are untouched. Install in PANSegNet/src/nnunet/training/network_training/.

Config: JSON file named by the environment variable F3_CONFIG, copied into the output folder. Fields:
  mode: 'real' | 'synth' | 'mixed'          renderer: 'v1' | 'v21' (ignored for mode 'real')        p: synthetic share (mode 'mixed')
  library_roots: {"v1": ".../f3_library/v1/nnUNetData_plans_v2.1_stage0", "v21": ".../f3_library/v21/..."}
  seed, epochs, iters_per_epoch, val_iters_per_epoch, smoke (bool: 1 epoch, 20 iterations, 5 validation iterations), batch_log_limit
What it changes relative to nnTransUNetTrainerV2 (nothing else): the training loader's case list (real / synthetic library / a mixture), the epoch count and the number of
iterations per epoch, the random seeds, and a per-batch composition log. Validation always uses the REAL fold-0 validation cases.
Data access rules enforced by assertions: library entries must come from fold-0 TRAINING cases only; no validation case and no external-centre case (AHN, MCA, NWU) may appear.
"""
import json
import os
import random
from collections import OrderedDict

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_pickle, maybe_mkdir_p

from nnunet.training.network_training.nnTransUNetTrainerV2 import nnTransUNetTrainerV2

EXTERNAL_PREFIXES = ('AHN', 'MCA', 'NWU')
MODES = ('real', 'synth', 'mixed')
RENDERERS = ('v1', 'v21')


def read_config():
    path = os.environ.get('F3_CONFIG')
    if not path or not os.path.isfile(path):
        raise RuntimeError('F3_CONFIG must point to a JSON config file')
    cfg = json.load(open(path))
    assert cfg['mode'] in MODES, cfg['mode']
    if cfg['mode'] != 'real':
        assert cfg['renderer'] in RENDERERS, cfg.get('renderer')
    if cfg['mode'] == 'mixed':
        assert 0.0 < float(cfg['p']) < 1.0
    for k in ('seed', 'epochs', 'iters_per_epoch', 'val_iters_per_epoch'):
        assert int(cfg[k]) > 0, k
    cfg['_path'] = path
    return cfg


def load_library(root, allowed_train, forbidden):
    """Dataset dict (nnU-Net v1 format) for a synthetic library; refuses anything outside the fold-0 training cases."""
    manifest = json.load(open(join(root, 'manifest.json')))
    ds = OrderedDict()
    for e in manifest['entries']:
        c = e['case']
        assert c in allowed_train, f'{c} is not a fold-0 training case'
        assert c not in forbidden, f'{c} is a validation case'
        assert not c.startswith(EXTERNAL_PREFIXES), f'{c} looks like an external-centre case'
        key = e['key']
        assert isfile(join(root, key + '.npy')) and isfile(join(root, key + '.pkl')), key
        ds[key] = OrderedDict(data_file=join(root, key + '.npz'), properties_file=join(root, key + '.pkl'),
                              properties=load_pickle(join(root, key + '.pkl')))
    return ds, manifest


def mixed_key_list(real_keys, synth_keys, p):
    """Key list for DataLoader3D (which draws uniformly with replacement) so that a draw is synthetic with probability p.
    Repetition counts of BOTH lists are the exact rational ratio (a single integer repeat of one list cannot reach every p)."""
    from fractions import Fraction
    ratio = Fraction(p).limit_denominator(100) * len(real_keys) / ((1 - Fraction(p).limit_denominator(100)) * len(synth_keys))  # r_synth / r_real
    r_s, r_r = ratio.numerator, ratio.denominator
    return list(real_keys) * r_r + list(synth_keys) * r_s


class BatchLogTap:
    """Iterator wrapper: appends one JSON line per batch (keys, synthetic flags, pancreas presence per sample); yields the batch UNCHANGED."""

    def __init__(self, generator, path, split, limit, state):
        self.generator, self.path, self.split, self.limit, self.state = generator, path, split, limit, state

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self.generator)
        n = self.state.get(self.split, 0)
        self.state[self.split] = n + 1
        if n < self.limit:
            tgt = batch['target'][0] if isinstance(batch['target'], (list, tuple)) else batch['target']
            tgt = tgt.numpy() if hasattr(tgt, 'numpy') else np.asarray(tgt)
            keys = list(batch['keys'])
            rec = dict(split=self.split, iteration=n, keys=keys, synthetic=['__' in k for k in keys],
                       pancreas_present=[bool((tgt[i] == 1).any()) for i in range(tgt.shape[0])],
                       pancreas_voxel_fraction=[float((tgt[i] == 1).mean()) for i in range(tgt.shape[0])])
            with open(self.path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        return batch

    next = __next__


class nnTransUNetTrainerV2_F3(nnTransUNetTrainerV2):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=True, stage=None,
                 unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data, deterministic, fp16)
        self.f3 = read_config()
        smoke = bool(self.f3.get('smoke', False))
        self.max_num_epochs = 1 if smoke else int(self.f3['epochs'])
        self.num_batches_per_epoch = 20 if smoke else int(self.f3['iters_per_epoch'])
        self.num_val_batches_per_epoch = 5 if smoke else int(self.f3['val_iters_per_epoch'])
        seed = int(self.f3['seed'])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._tap_state = {}
        self._batch_log = None

    def initialize(self, training=True, force_load_plans=False):
        super().initialize(training, force_load_plans)  # also finalises self.output_folder (fold_X)
        maybe_mkdir_p(self.output_folder)
        with open(join(self.output_folder, 'f3_config_effective.json'), 'w') as f:
            json.dump({k: v for k, v in self.f3.items()}, f, indent=1)
        self._batch_log = join(self.output_folder, 'batch_composition.jsonl')
        if isfile(self._batch_log):
            os.remove(self._batch_log)

    def get_basic_generators(self):
        dl_tr, dl_val = super().get_basic_generators()  # real fold-0 train / validation datasets (self.dataset_tr / self.dataset_val)
        train, val = set(self.dataset_tr.keys()), set(self.dataset_val.keys())
        assert not (train & val) and len(train) == 250 and len(val) == 63, (len(train), len(val))
        assert not any(k.startswith(EXTERNAL_PREFIXES) for k in train | val)
        mode = self.f3['mode']
        self.print_to_log_file('F3 mode: %s, renderer: %s, p: %s' % (mode, self.f3.get('renderer'), self.f3.get('p')))
        if mode == 'real':
            return dl_tr, dl_val
        lib, manifest = load_library(self.f3['library_roots'][self.f3['renderer']], train, val)
        assert dl_tr._data is self.dataset_tr
        if mode == 'synth':
            dl_tr._data = lib
            dl_tr.list_of_keys = list(lib.keys())
        else:
            both = OrderedDict(list(self.dataset_tr.items()) + list(lib.items()))
            dl_tr._data = both
            dl_tr.list_of_keys = mixed_key_list(list(self.dataset_tr.keys()), list(lib.keys()), float(self.f3['p']))
        self.print_to_log_file('F3 training pool: %d draw-list entries from %d library volumes; manifest renderer %s' %
                               (len(dl_tr.list_of_keys), len(lib), manifest.get('renderer')))
        return dl_tr, dl_val

    def run_iteration(self, data_generator, do_backprop=True, run_online_evaluation=False):
        split = 'train' if do_backprop else 'val'
        tap = BatchLogTap(data_generator, self._batch_log, split, int(self.f3.get('batch_log_limit', 300)), self._tap_state)
        return super().run_iteration(tap, do_backprop, run_online_evaluation)
