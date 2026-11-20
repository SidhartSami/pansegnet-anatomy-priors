"""CPU tests of the F3 supervisor's pure decision logic (log parsing, abort conditions, pace warning, renderer selection, metrics extraction). No GPU, no training."""
import json
import os
import sys
import tempfile

sys.path.insert(0, '/raid2/sidhart/pansegnet/f3')
import f3_supervisor as S  # noqa: E402

SMOKE_LOG = '/raid2/sidhart/pansegnet/smoke_results/nnUNet/3d_fullres/Task210_PancreasT1MRI/nnTransUNetTrainerV2_F3__nnUNetPlansv2.1/fold_0'


def rec(epoch, sec=80.0, loss=0.3, dice=0.8):
    return dict(epoch=epoch, train_loss=loss, val_loss=loss, online_dice=dice, seconds=sec)


def test_parses_a_real_nnunet_training_log():
    import glob
    logs = glob.glob(f'{SMOKE_LOG}/training_log_*.txt')
    assert logs
    recs = S.parse_training_log(logs[-1])
    assert len(recs) == 1 and recs[0]['epoch'] == 0
    assert abs(recs[0]['train_loss'] - 0.3498) < 1e-9 and abs(recs[0]['online_dice'] - 0.0028) < 1e-9 and 70 < recs[0]['seconds'] < 80


def test_abort_on_nonfinite_loss():
    recs = [rec(i) for i in range(5)] + [rec(5, loss=float('nan'))]
    assert S.abort_reason('synth_v1', recs, 600).startswith('NONFINITE_LOSS')
    assert S.abort_reason('synth_v1', [rec(i) for i in range(5)], 600) is None


def test_abort_when_real_only_online_dice_is_low_at_epoch_20_only():
    recs = [rec(i, dice=0.8) for i in range(25)]
    recs[20]['online_dice'] = 0.3
    assert S.abort_reason('real', recs, 3000).startswith('REAL_ONLY_ONLINE_DICE_BELOW_0.5')
    assert S.abort_reason('synth_v1', recs, 3000) is None  # a low Dice is informative for the synthetic-only arms, not a fault
    recs[20]['online_dice'] = 0.6
    assert S.abort_reason('real', recs, 3000) is None


def test_abort_when_the_run_cannot_finish_within_four_hours():
    slow = [rec(i, sec=160.0) for i in range(10)]
    assert S.abort_reason('real', slow, 1600).startswith('CANNOT_FINISH_IN_4H')
    ok = [rec(i, sec=90.0) for i in range(10)]
    assert S.abort_reason('real', ok, 900) is None
    assert S.abort_reason('real', slow[:9], 1600) is None  # judged only from epoch 10


def test_pace_warning():
    assert S.pace_warning([rec(0, 80), rec(1, 160), rec(2, 170), rec(3, 180)])
    assert not S.pace_warning([rec(0, 200), rec(1, 100), rec(2, 100), rec(3, 100)])  # epoch 0 (start-up) is ignored
    assert not S.pace_warning([rec(0), rec(1)])


def test_renderer_selection_rule():
    assert S.select_renderer(0.70, 0.50) == 'v1'
    assert S.select_renderer(0.50, 0.70) == 'v21'
    assert S.select_renderer(0.695, 0.700) == 'v1'  # difference below 1 Dice point -> v1
    assert S.select_renderer(0.700, 0.695) == 'v1'
    assert S.select_renderer(0.60, 0.611) == 'v21'


def test_final_metrics_extraction():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f'{d}/{S.TASK_DIR}/validation_raw')
        summ = {'results': {'all': [{'reference': f'/x/CASE_{i}.nii.gz', '1': {'Dice': 0.5 + 0.1 * i, 'Hausdorff Distance 95': 5.0 + i, 'Avg. Symmetric Surface Distance': 1.0 + i}} for i in range(5)]}}
        json.dump(summ, open(f'{d}/{S.TASK_DIR}/validation_raw/summary.json', 'w'))
        m = S.final_metrics(d)
        assert m['n_cases'] == 5 and abs(m['mean_dice'] - 0.7) < 1e-9 and abs(m['mean_hd95'] - 7.0) < 1e-9 and m['cases_ge_0_5'] == 5 and m['cases_ge_0_8'] == 2
        assert S.final_metrics('/nonexistent') is None


def test_results_folders_never_touch_the_historical_results():
    assert not S.RES.startswith(S.HISTORICAL) and S.RES.startswith('/raid2/sidhart/pansegnet/f3_results')
    assert S.GPU == 1  # never GPU 0


def test_provenance_hashes_cover_both_libraries_and_all_configs():
    p = S.provenance()
    assert p['n_files_v1'] >= 1000 and p['n_files_v21'] >= 1000
    assert {'manifest_v1', 'manifest_v21', 'f3_real.json', 'f3_synth_v1.json', 'f3_synth_v21.json', 'f3_mixed_v1.json', 'f3_mixed_v21.json'} <= set(p)
    assert S.provenance() == p  # stable
