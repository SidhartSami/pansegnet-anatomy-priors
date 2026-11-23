"""Generic supervisor for one full training arm (generalised from anatprior_supervisor.py, which ran experiment B). Server side, one run per call, NO restarts.
Usage: python run_supervisor.py NAME TRAINER TASK_ID TASK_DIRNAME [ENV=VAL ...]   e.g. domrand nnTransUNetTrainerV2_DomRand 210 Task210_PancreasT1MRI DOMRAND_SEED=12345
Launches `nnUNet_train 3d_fullres TRAINER TASK_ID 0` in a NEW results folder (never the historical one) on GPU 1 only, after checking that GPU 1 is idle
(<= 1000 MiB; waits at most 60 min), samples GPU memory/utilisation every 30 s, parses the nnU-Net log each cycle, and writes status.json / metrics.json / curves.json / provenance.json.
Abort conditions (fixed BEFORE the run, anchored on the measured baseline: online pancreas Dice 0.826 at epoch 49 and 0.834 at epoch 99; 81.5 s median epoch):
  non-finite loss or loss components; free disk < 20 GB; online pancreas Dice < 0.70 at epoch 50 or < 0.75 at epoch 100 (a clear pancreas-performance failure);
  projected total wall time (judged from epoch 10) beyond RUN_LIMIT_H; GPU not idle after 60 min. Nothing else stops the run and the configuration is never changed mid-run.
Results: /raid2/sidhart/pansegnet/runs_results/NAME (new folder), logs: runs_logs/NAME.
"""
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, '/raid2/sidhart/pansegnet/f3')
import f3_supervisor as S  # noqa: E402  (log parsing, GPU/disk helpers; the F3 abort rules are NOT reused)

R = '/raid2/sidhart/pansegnet'
NAME, TRAINER, TASK_ID, TASK_NAME = sys.argv[1:5]
EXTRA_ENV = dict(a.split('=', 1) for a in sys.argv[5:])
S.RUNS = f'{R}/runs_logs'  # the helper's log() writes under RUNS: keep it away from the historical F3 record (f3_runs)
RES = f'{R}/runs_results/{NAME}'
OUT = f'{R}/runs_logs/{NAME}'
HISTORICAL = f'{R}/nnunet_train/results'
TASK_DIR = f'nnUNet/3d_fullres/{TASK_NAME}/{TRAINER}__nnUNetPlansv2.1/fold_0'
SEED = int(EXTRA_ENV.get('DOMRAND_SEED', EXTRA_ENV.get('ANATPRIOR_SEED', '12345')))
AUX = EXTRA_ENV.get('ANATPRIOR_AUX_DICE_WEIGHT')
EPOCHS = 600
LIMIT_S = float(os.environ.get('RUN_LIMIT_H', '24')) * 3600  # abort-only parameter: wall-time projection limit (hours); 40 h for runs that share the GPU with another of our jobs
BASELINE_ONLINE = {49: 0.8260, 99: 0.8341}


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    pre = f'{R}/nnunet_train/preprocessed/{TASK_NAME}'
    nn = f'{R}/PANSegNet/src/nnunet/training'
    files = {'trainer': f'{nn}/network_training/{TRAINER}.py', 'splits_final': f'{pre}/splits_final.pkl', 'plans': f'{pre}/nnUNetPlansv2.1_plans_3D.pkl',
             'dataset_json': f'{pre}/dataset.json', 'baseline_trainer': f'{nn}/network_training/nnTransUNetTrainerV2.py'}
    if os.path.isfile(f'{pre}/validity.json'):
        files['validity_json'] = f'{pre}/validity.json'
        files['loss'] = f'{nn}/loss_functions/partial_label_loss.py'
    return {k: md5(v) for k, v in files.items()}


def abort_reason(recs, comps, elapsed_s):
    for r in recs:
        for k in ('train_loss', 'val_loss'):
            if r[k] is not None and not math.isfinite(r[k]):
                return f'NONFINITE_LOSS (epoch {r["epoch"]}, {k})'
    for c in comps:
        for phase in c['components'].values():
            for res in phase.values():
                for k, v in res.items():
                    if isinstance(v, float) and not math.isfinite(v):
                        return f'NONFINITE_LOSS_COMPONENT (epoch {c["epoch"]}, {k})'
    if S.disk_free_gb() < 20:
        return 'DISK_BELOW_20GB'
    if len(recs) > 50 and recs[50]['online_dice'] is not None and recs[50]['online_dice'] < 0.70:
        return f'PANCREAS_ONLINE_DICE_BELOW_0.70_AT_EPOCH_50 ({recs[50]["online_dice"]:.3f}; baseline 0.826)'
    if len(recs) > 100 and recs[100]['online_dice'] is not None and recs[100]['online_dice'] < 0.75:
        return f'PANCREAS_ONLINE_DICE_BELOW_0.75_AT_EPOCH_100 ({recs[100]["online_dice"]:.3f}; baseline 0.834)'
    if len(recs) >= 10:
        mean_s = sum(r['seconds'] for r in recs[2:10]) / 8.0
        projected = elapsed_s + mean_s * (EPOCHS - len(recs)) + 1800
        if projected > LIMIT_S:
            return f'PROJECTED_BEYOND_LIMIT (mean epoch {mean_s:.0f}s, projected {projected / 3600:.1f}h, limit {LIMIT_S / 3600:.0f}h)'
    return None


def read_components(path):
    if not os.path.isfile(path):
        return []
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def foreign_gpu_mem_mib():
    """GPU memory (MiB) used on S.GPU by processes that are NOT ours (other users' jobs). Our own jobs may share the GPU with each other."""
    uuid = subprocess.run(['nvidia-smi', '-i', str(S.GPU), '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    me = os.environ.get('USER') or subprocess.run(['whoami'], capture_output=True, text=True).stdout.strip()
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    foreign = 0
    for line in out.strip().splitlines():
        g, pid, mem = [x.strip() for x in line.split(',')]
        if g != uuid:
            continue
        owner = subprocess.run(['ps', '-o', 'user=', '-p', pid], capture_output=True, text=True).stdout.strip()
        if owner != me:
            foreign += int(mem)
    return foreign


def wait_for_gpu_without_foreign_jobs(max_wait_s=3600):
    """Start only when no other user's process is on the GPU and at least 14 GiB are free (two of our PanSegNet jobs need about 9 GiB each)."""
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        used, _ = S.gpu_state()
        if foreign_gpu_mem_mib() <= 500 and 32768 - used >= 14000:
            return True
        time.sleep(60)
    return False


def main():
    os.makedirs(OUT, exist_ok=True)
    assert RES.startswith(f'{R}/runs_results') and not RES.startswith(HISTORICAL)
    prov = provenance()
    json.dump(dict(name=NAME, trainer=TRAINER, task=TASK_NAME, env=EXTRA_ENV, epochs=EPOCHS, hashes=prov, results_folder=RES, gpu=S.GPU), open(f'{OUT}/provenance.json', 'w'), indent=1)
    S.log(f'supervisor {NAME}: provenance recorded')
    if not wait_for_gpu_without_foreign_jobs():
        S.log('GPU NOT IDLE after 60 min: not started')
        open(f'{OUT}/FINISHED', 'w').write('NOT_STARTED GPU_NOT_IDLE')
        return
    os.makedirs(RES, exist_ok=True)
    exports = ' '.join(f'{k}={v}' for k, v in EXTRA_ENV.items())
    cmd = (f'source {R}/scripts/train_env.sh; export RESULTS_FOLDER={RES} CUDA_VISIBLE_DEVICES={S.GPU} nnUNet_n_proc_DA=8 {exports}; '
           f'unset ANATPRIOR_SMOKE DOMRAND_SMOKE; exec nnUNet_train 3d_fullres {TRAINER} {TASK_ID} 0')
    t0 = time.time()
    start = S.now()
    S.log(f'START {NAME} ({TRAINER}, env {EXTRA_ENV}), GPU memory before {S.gpu_state()[0]} MiB')
    proc = subprocess.Popen(['bash', '-c', cmd], stdout=open(f'{OUT}/nnunet_stdout.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    smi = open(f'{OUT}/gpu_samples.csv', 'w')
    smi.write('utc,elapsed_s,gpu_mem_used_mib,gpu_util_pct\n')
    peak, reason, recs, comps = 0, None, [], []
    while proc.poll() is None:
        time.sleep(S.SAMPLE_S)
        used, util = S.gpu_state()
        peak = max(peak, used)
        el = time.time() - t0
        smi.write(f'{S.now()},{el:.0f},{used},{util}\n')
        smi.flush()
        logs = glob.glob(f'{RES}/{TASK_DIR}/training_log_*.txt')
        recs = S.parse_training_log(logs[-1]) if logs else []
        comps = read_components(f'{RES}/{TASK_DIR}/loss_components.jsonl')
        last = comps[-1]['components']['train'] if comps and 'train' in comps[-1]['components'] else {}
        full = next(iter(last.values())) if last else {}
        mean_s = sum(r['seconds'] for r in recs[2:12]) / max(len(recs[2:12]), 1) if len(recs) > 3 else None
        json.dump(dict(started=start, elapsed_s=round(el), epochs_completed=len(recs), last_epoch_seconds=recs[-1]['seconds'] if recs else None,
                       mean_epoch_seconds_early=mean_s, projected_total_hours=(round((el + mean_s * (EPOCHS - len(recs))) / 3600, 2) if mean_s else None),
                       last_online_pancreas_dice=recs[-1]['online_dice'] if recs else None, last_train_loss=recs[-1]['train_loss'] if recs else None,
                       last_pancreas_term=full.get('pancreas_term'), last_aux_term=full.get('aux_term'), gpu_mem_mib=used, peak_gpu_mem_mib=peak),
                  open(f'{OUT}/status.json', 'w'))
        reason = 'TIME_LIMIT' if el > LIMIT_S else abort_reason(recs, comps, el)
        if reason:
            S.log(f'ABORT {reason}')
            S.kill_group(proc)
            break
    code = proc.wait()
    smi.close()
    logs = glob.glob(f'{RES}/{TASK_DIR}/training_log_*.txt')
    recs = S.parse_training_log(logs[-1]) if logs else []
    json.dump(recs, open(f'{OUT}/curves.json', 'w'))
    sp = f'{RES}/{TASK_DIR}/validation_raw/summary.json'
    met = None
    if os.path.isfile(sp):
        d = json.load(open(sp))
        keys = ('Dice', 'Hausdorff Distance 95', 'Avg. Symmetric Surface Distance', 'Precision', 'Recall')
        per = {c['reference'].split('/')[-1]: {k: c['1'][k] for k in keys} for c in d['results']['all']}
        met = dict(n_cases=len(per), per_case=per)
        json.dump(per, open(f'{OUT}/per_case_validation_class1.json', 'w'))
    status = 'ABORTED' if reason else ('COMPLETED' if (code == 0 and met and len(recs) >= EPOCHS) else 'FAILED')
    rec = dict(status=status, abort_reason=reason, exit_code=code, start=start, end=S.now(), wall_seconds=round(time.time() - t0), epochs_completed=len(recs),
               median_epoch_seconds=sorted(r['seconds'] for r in recs)[len(recs) // 2] if recs else None, peak_gpu_mem_used_mib=peak,
               final_online_pancreas_dice=recs[-1]['online_dice'] if recs else None, results_folder=RES,
               checkpoint=f'{RES}/{TASK_DIR}/model_final_checkpoint.model')
    json.dump(rec, open(f'{OUT}/metrics.json', 'w'), indent=1)
    S.log(f'END {NAME}: {status}, wall {rec["wall_seconds"] / 3600:.2f} h, epochs {len(recs)}')
    open(f'{OUT}/FINISHED', 'w').write(S.now() + ' ' + status)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        S.log(f'SUPERVISOR EXCEPTION: {e!r}')
        os.makedirs(OUT, exist_ok=True)
        open(f'{OUT}/FINISHED', 'w').write(S.now() + ' EXCEPTION ' + repr(e))
        raise
