"""F3 supervisor (server side, one process in one tmux session; NOT a local watcher). Runs the four approved F3 arms SEQUENTIALLY:
real-only -> synthetic-only v1 -> synthetic-only v2.1 -> mixed (p = 0.5) with the renderer chosen by the pre-specified rule (the synthetic-data specification section 2).

Per run it: checks that GPU 1 is idle (<= 1000 MiB; never GPU 0; waits at most 60 min, else stops), verifies that the libraries and configs are unchanged since the start,
launches `nnUNet_train 3d_fullres nnTransUNetTrainerV2_F3 210 0` in its OWN results folder, samples GPU memory/utilisation every 30 s, parses the training log, enforces the
hard 4 h limit and the abort conditions, and writes metrics.json / curves.json / timeline.jsonl / status.json. It stops the whole chain on any failure or abort and never restarts a run.
Abort conditions: non-finite loss; free disk < 20 GB; real-only online Dice < 0.5 at epoch 20; projected end beyond the 4 h limit (judged from epoch 10); GPU not idle after 60 min;
real-only final mean Dice < 0.80 (pipeline check of the synthetic-data specification section 6: the other arms are then not run, because their results could not be interpreted).
Usage (inside tmux): python f3_supervisor.py
"""
import datetime
import glob
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

R = '/raid2/sidhart/pansegnet'
RUNS = f'{R}/f3_runs'
RES = f'{R}/f3_results'
HISTORICAL = f'{R}/nnunet_train/results'
CFG = f'{R}/f3/configs'
LIB = {'v1': f'{R}/f3_library/v1/nnUNetData_plans_v2.1_stage0', 'v21': f'{R}/f3_library/v21/nnUNetData_plans_v2.1_stage0'}
GPU = 1
LIMIT_S = 4 * 3600
SAMPLE_S = 30
EPOCHS = 100
TASK_DIR = 'nnUNet/3d_fullres/Task210_PancreasT1MRI/nnTransUNetTrainerV2_F3__nnUNetPlansv2.1/fold_0'


def now():
    return datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')


def log(msg):
    line = f'[{now()}] {msg}'
    print(line, flush=True)
    os.makedirs(RUNS, exist_ok=True)
    with open(f'{RUNS}/supervisor.log', 'a') as f:
        f.write(line + '\n')


def timeline(**kw):
    kw['utc'] = now()
    with open(f'{RUNS}/timeline.jsonl', 'a') as f:
        f.write(json.dumps(kw) + '\n')


def gpu_state(i=GPU):
    out = subprocess.run(['nvidia-smi', '-i', str(i), '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().split(',')
    return int(out[0]), int(out[1])


def disk_free_gb(path='/raid2'):
    return shutil.disk_usage(path).free / 2 ** 30


def file_md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    """Hashes of the manifests and configs: the libraries must not change during F3."""
    d = {}
    for r, root in LIB.items():
        m = json.load(open(f'{root}/manifest.json'))
        assert len(m['entries']) == 1000 and m['fold0_train_only'], r
        d[f'manifest_{r}'] = file_md5(f'{root}/manifest.json')
        d[f'n_files_{r}'] = len(glob.glob(f'{root}/*.npy'))
    for c in sorted(glob.glob(f'{CFG}/f3_*.json')):
        d[os.path.basename(c)] = file_md5(c)
    return d


def parse_training_log(path):
    """List of per-epoch records from an nnU-Net v1 training log."""
    recs = []
    cur = None
    for line in open(path, errors='ignore'):
        m = re.search(r'epoch:\s+(\d+)\s*$', line)
        if m:
            cur = dict(epoch=int(m.group(1)), train_loss=None, val_loss=None, online_dice=None, seconds=None)
            recs.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r'train loss\s*:\s*(\S+)', line)
        if m:
            cur['train_loss'] = float(m.group(1))
        m = re.search(r'validation loss:\s*(\S+)', line)
        if m:
            cur['val_loss'] = float(m.group(1))
        m = re.search(r'Average global foreground Dice:\s*\[([^\]]*)\]', line)
        if m:
            vals = [float(x) for x in m.group(1).split(',') if x.strip()]
            cur['online_dice'] = vals[0] if vals else None
        m = re.search(r'This epoch took\s+([\d.]+)', line)
        if m:
            cur['seconds'] = float(m.group(1))
    return [r for r in recs if r['seconds'] is not None]  # completed epochs only


def abort_reason(arm, recs, elapsed_s):
    """Pre-specified abort conditions (the synthetic-data specification section 7). Returns a reason string or None."""
    for r in recs:
        for k in ('train_loss', 'val_loss'):
            if r[k] is not None and not math.isfinite(r[k]):
                return f'NONFINITE_LOSS (epoch {r["epoch"]}, {k})'
    if disk_free_gb() < 20:
        return 'DISK_BELOW_20GB'
    if arm == 'real' and len(recs) > 20 and recs[20]['online_dice'] is not None and recs[20]['online_dice'] < 0.5:
        return f'REAL_ONLY_ONLINE_DICE_BELOW_0.5_AT_EPOCH_20 ({recs[20]["online_dice"]:.3f})'
    if len(recs) >= 10:
        mean_s = sum(r['seconds'] for r in recs[2:10]) / 8.0
        projected = elapsed_s + mean_s * (EPOCHS - len(recs)) + 900  # 15 min margin for the final validation
        if projected > LIMIT_S:
            return f'CANNOT_FINISH_IN_4H (mean epoch {mean_s:.0f}s, projected {projected / 3600:.2f}h)'
    return None


def pace_warning(recs):
    return len(recs) >= 4 and sum(r['seconds'] for r in recs[1:4]) / 3.0 > 150


def select_renderer(d_v1, d_v21):
    """Pre-specified rule: higher synthetic-only final mean validation Dice; if the difference is below 0.01 Dice (1 point), v1."""
    if abs(d_v1 - d_v21) < 0.01:
        return 'v1'
    return 'v1' if d_v1 > d_v21 else 'v21'


def final_metrics(run_dir):
    p = f'{run_dir}/{TASK_DIR}/validation_raw/summary.json'
    if not os.path.isfile(p):
        return None
    d = json.load(open(p))
    cases = {c['reference'].split('/')[-1]: (c['1']['Dice'], c['1']['Hausdorff Distance 95'], c['1']['Avg. Symmetric Surface Distance']) for c in d['results']['all']}
    dice = [v[0] for v in cases.values()]
    hd = [v[1] for v in cases.values() if v[1] == v[1]]
    assd = [v[2] for v in cases.values() if v[2] == v[2]]
    return dict(n_cases=len(cases), mean_dice=sum(dice) / len(dice), mean_hd95=sum(hd) / len(hd), mean_assd=sum(assd) / len(assd),
                cases_ge_0_5=sum(x >= 0.5 for x in dice), cases_ge_0_8=sum(x >= 0.8 for x in dice), per_case=cases)


def wait_for_idle_gpu(max_wait_s=3600):
    t0 = time.time()
    while True:
        used, util = gpu_state()
        if used <= 1000:
            return True
        if time.time() - t0 > max_wait_s:
            return False
        log(f'GPU {GPU} busy ({used} MiB, {util}%): waiting')
        time.sleep(120)


def kill_group(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        time.sleep(20)
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_arm(arm, cfg_name, prov):
    run_dir = f'{RES}/{arm}'
    assert run_dir.startswith(R + '/f3_results') and not run_dir.startswith(HISTORICAL)
    out = f'{RUNS}/{arm}'
    os.makedirs(out, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)
    assert provenance() == prov, 'the libraries or configs changed during F3: refusing to continue'
    if not wait_for_idle_gpu():
        return dict(arm=arm, status='NOT_STARTED', reason='GPU_NOT_IDLE_AFTER_60_MIN')
    cfg = f'{CFG}/{cfg_name}.json'
    cmd = (f'source {R}/scripts/train_env.sh; export RESULTS_FOLDER={run_dir} F3_CONFIG={cfg} CUDA_VISIBLE_DEVICES={GPU} nnUNet_n_proc_DA=8; '
           f'exec nnUNet_train 3d_fullres nnTransUNetTrainerV2_F3 210 0')
    t0 = time.time()
    start = now()
    timeline(event='start', arm=arm, config=cfg_name, gpu_used_mib_before=gpu_state()[0])
    log(f'START {arm} ({cfg_name})')
    stdout = open(f'{out}/nnunet_stdout.log', 'w')
    proc = subprocess.Popen(['bash', '-c', cmd], stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True)
    smi = open(f'{out}/gpu_samples.csv', 'w')
    smi.write('utc,elapsed_s,gpu_mem_used_mib,gpu_util_pct\n')
    peak_mem, reason, warned, recs = 0, None, False, []
    while proc.poll() is None:
        time.sleep(SAMPLE_S)
        used, util = gpu_state()
        peak_mem = max(peak_mem, used)
        elapsed = time.time() - t0
        smi.write(f'{now()},{elapsed:.0f},{used},{util}\n')
        smi.flush()
        logs = glob.glob(f'{run_dir}/{TASK_DIR}/training_log_*.txt')
        recs = parse_training_log(logs[-1]) if logs else []
        if not warned and pace_warning(recs):
            warned = True
            log(f'{arm}: PACE WARNING (mean of epochs 1-3 above 150 s)')
            timeline(event='pace_warning', arm=arm)
        json.dump(dict(arm=arm, started=start, elapsed_s=round(elapsed), epochs_completed=len(recs), last_epoch_seconds=recs[-1]['seconds'] if recs else None,
                       last_online_dice=recs[-1]['online_dice'] if recs else None, gpu_mem_mib=used, peak_gpu_mem_mib=peak_mem),
                  open(f'{RUNS}/status.json', 'w'))
        if elapsed > LIMIT_S:
            reason = 'TIME_LIMIT_4H'
        else:
            reason = abort_reason(arm, recs, elapsed)
        if reason:
            log(f'{arm}: ABORT {reason}')
            kill_group(proc)
            break
    code = proc.wait()
    end = now()
    smi.close()
    logs = glob.glob(f'{run_dir}/{TASK_DIR}/training_log_*.txt')
    recs = parse_training_log(logs[-1]) if logs else []
    json.dump(recs, open(f'{out}/curves.json', 'w'))
    met = final_metrics(run_dir)
    status = 'ABORTED' if reason else ('COMPLETED' if (code == 0 and met is not None and len(recs) >= EPOCHS) else 'FAILED')
    rec = dict(arm=arm, config=cfg_name, status=status, abort_reason=reason, exit_code=code, start=start, end=end, wall_seconds=round(time.time() - t0),
               epochs_completed=len(recs), median_epoch_seconds=sorted(r['seconds'] for r in recs)[len(recs) // 2] if recs else None,
               peak_gpu_mem_used_mib=peak_mem, final_online_dice=recs[-1]['online_dice'] if recs else None, final_train_loss=recs[-1]['train_loss'] if recs else None,
               final_validation=({k: v for k, v in met.items() if k != 'per_case'} if met else None),
               checkpoint=f'{run_dir}/{TASK_DIR}/model_final_checkpoint.model', run_dir=run_dir)
    json.dump(rec, open(f'{out}/metrics.json', 'w'), indent=1)
    if met:
        json.dump(met['per_case'], open(f'{out}/per_case_validation.json', 'w'))
    timeline(event='end', **{k: v for k, v in rec.items() if k != 'final_validation'})
    log(f'END {arm}: {status} wall {rec["wall_seconds"] / 3600:.2f} h, epochs {len(recs)}, mean Dice {met["mean_dice"] if met else None}')
    return rec


def main():
    os.makedirs(RUNS, exist_ok=True)
    prov = provenance()
    json.dump(prov, open(f'{RUNS}/provenance.json', 'w'), indent=1)
    timeline(event='chain_start', provenance=prov)
    results = {}
    for arm, cfg in [('real', 'f3_real'), ('synth_v1', 'f3_synth_v1'), ('synth_v21', 'f3_synth_v21'), ('mixed', None)]:
        if arm == 'mixed':
            sel = select_renderer(results['synth_v1']['final_validation']['mean_dice'], results['synth_v21']['final_validation']['mean_dice'])
            json.dump(dict(rule='higher synthetic-only mean validation Dice; difference < 0.01 -> v1', v1=results['synth_v1']['final_validation']['mean_dice'],
                           v21=results['synth_v21']['final_validation']['mean_dice'], selected=sel), open(f'{RUNS}/renderer_selection.json', 'w'), indent=1)
            cfg = f'f3_mixed_{sel}'
            log(f'renderer selected for the mixed run: {sel}')
        rec = run_arm(arm, cfg, prov)
        results[arm] = rec
        if rec['status'] != 'COMPLETED':
            log(f'CHAIN STOPPED after {arm}: {rec["status"]} {rec.get("abort_reason") or rec.get("reason")}')
            timeline(event='chain_stopped', arm=arm, status=rec['status'], reason=rec.get('abort_reason') or rec.get('reason'))
            break
        if arm == 'real' and rec['final_validation']['mean_dice'] < 0.80:
            log(f'CHAIN STOPPED: real-only mean Dice {rec["final_validation"]["mean_dice"]:.4f} < 0.80 (pipeline check of the synthetic-data specification section 6)')
            timeline(event='chain_stopped', arm=arm, status='PIPELINE_CHECK_FAILED', reason='real-only mean Dice below 0.80')
            break
    else:
        timeline(event='chain_complete')
        log('CHAIN COMPLETE')
    open(f'{RUNS}/CHAIN_FINISHED', 'w').write(now())


if __name__ == '__main__':
    try:
        main()
    except Exception as e:  # never swallow: record and stop
        log(f'SUPERVISOR EXCEPTION: {e!r}')
        open(f'{RUNS}/CHAIN_FINISHED', 'w').write(now() + ' EXCEPTION ' + repr(e))
        raise
