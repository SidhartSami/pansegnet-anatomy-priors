"""CPU tests of the anatomy-prior supervisor's abort logic and provenance (no GPU, no training)."""
import sys

sys.path.insert(0, '/raid2/sidhart/pansegnet/f3')
import anatprior_supervisor as A  # noqa: E402
import f3_supervisor as S  # noqa: E402


def rec(epoch, sec=82.0, loss=-0.5, dice=0.84):
    return dict(epoch=epoch, train_loss=loss, val_loss=loss, online_dice=dice, seconds=sec)


def comp(epoch, **kw):
    r = dict(total=1.0, ce=0.5, dice_loss=-0.5, pancreas_dice=0.8, organ_dice=0.7, pancreas_term=-0.8, aux_term=-0.35)
    r.update(kw)
    return dict(epoch=epoch, components=dict(train={'32x224x224': r}, val={'32x224x224': dict(r)}))


def test_healthy_run_is_not_aborted():
    assert A.abort_reason([rec(i) for i in range(120)], [comp(i) for i in range(120)], 9000) is None


def test_nonfinite_loss_and_component_abort():
    assert A.abort_reason([rec(0), rec(1, loss=float('inf'))], [], 100).startswith('NONFINITE_LOSS')
    assert A.abort_reason([rec(0)], [comp(0, aux_term=float('nan'))], 100).startswith('NONFINITE_LOSS_COMPONENT')


def test_pancreas_deterioration_thresholds_are_anchored_on_the_baseline():
    recs = [rec(i, dice=0.8) for i in range(60)]
    recs[50]['online_dice'] = 0.60
    assert A.abort_reason(recs, [], 5000).startswith('PANCREAS_ONLINE_DICE_BELOW_0.70_AT_EPOCH_50')
    recs[50]['online_dice'] = 0.80
    recs += [rec(i, dice=0.8) for i in range(60, 110)]
    recs[100]['online_dice'] = 0.70
    assert A.abort_reason(recs, [], 9000).startswith('PANCREAS_ONLINE_DICE_BELOW_0.75_AT_EPOCH_100')
    recs[100]['online_dice'] = 0.80
    assert A.abort_reason(recs, [], 9000) is None
    assert A.BASELINE_ONLINE == {49: 0.8260, 99: 0.8341}


def test_projection_abort_only_when_pace_would_exceed_24h():
    slow = [rec(i, sec=160.0) for i in range(12)]
    assert A.abort_reason(slow, [], 2000).startswith('PROJECTED_BEYOND_24H')  # 160 s x 588 + margin > 24 h
    normal = [rec(i, sec=95.0) for i in range(12)]
    assert A.abort_reason(normal, [], 1200) is None  # about 16 h


def test_results_are_kept_away_from_the_historical_folders_and_provenance_is_complete():
    assert A.RES.startswith('/raid2/sidhart/pansegnet/anatprior_results') and not A.RES.startswith(A.HISTORICAL)
    assert S.RUNS == '/raid2/sidhart/pansegnet/anatprior_runs'  # not the F3 record
    p = A.provenance()
    assert set(p) == {'trainer', 'loss', 'validity_json', 'splits_final', 'plans_task211', 'dataset_json', 'baseline_trainer'}
    assert A.SEED == 12345 and A.AUX == 0.5 and A.EPOCHS == 600 and S.GPU == 1
