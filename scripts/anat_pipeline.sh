#!/usr/bin/env bash
# Option A end-to-end, unattended, inside one tmux session. Stops (and logs why) at the first failed gate.
#  1 pseudo-label with TotalSegmentator MRI  ->  2 build Task211 (+gates)  ->  3 plan/preprocess (+plans check, copy fold-0 split)
#  4 train nnU-Net 600 epochs on an idle GPU  ->  5 paired comparison. Everything stays under /raid2/sidhart/.
R=/raid2/sidhart/pansegnet; A=$R/anat_prior; mkdir -p $A/logs
LOG=$A/logs/pipeline.log
log() { echo "[$(date -Is)] $*" | tee -a $LOG; }
fail() { log "PIPELINE_FAILED: $*"; exit 1; }
wait_gpu() {  # a GPU counts as free only if memory.used <= 1000 MiB (server rule)
  while true; do
    for i in 1 0; do
      U=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      if [ "$U" -le 1000 ]; then echo $i; return; fi
    done
    sleep 60
  done
}

# 1) pseudo-labels
GPU=$(wait_gpu); log "step1 pseudo-labelling on GPU $GPU"
export TOTALSEG_HOME_DIR=/raid2/sidhart/tsmr_work/ts_home TMPDIR=/raid2/sidhart/tsmr_work/tmp
export CUDA_VISIBLE_DEVICES=$GPU
/raid2/sidhart/envs/tsmr/bin/python -c "
import json
from totalsegmentator.map_to_binary import class_map
json.dump({v: k for k, v in class_map['total_mr'].items()}, open('$A/ts_name2id.json', 'w'))" || fail "cannot read TS class map"
/raid2/sidhart/envs/tsmr/bin/python $R/scripts/anat_ts_pseudolabel.py >> $A/logs/pseudolabel.log 2>&1
grep -q PSEUDOLABEL_DONE $A/logs/pseudolabel.log || fail "pseudo-labelling did not finish (see logs/pseudolabel.log)"
unset CUDA_VISIBLE_DEVICES

# 2) build Task211 with gates
source $R/scripts/train_env.sh
python $R/scripts/anat_build_task211.py >> $A/logs/build.log 2>&1 || fail "build/gates failed (see logs/build.log, build_report.json)"

# 3) plan + preprocess, then make sure the plans equal Task210's so the A/B is clean
nice -n 10 nnUNet_plan_and_preprocess -t 211 -pl2d None -tl 6 -tf 6 >> $A/logs/preprocess.log 2>&1 || fail "preprocess failed"
python - <<'EOF' >> $A/logs/plans_check.log 2>&1 || fail "plans differ from Task210 (see logs/plans_check.log)"
import pickle, sys
P = '/raid2/sidhart/pansegnet/nnunet_train/preprocessed/%s/nnUNetPlansv2.1_plans_3D.pkl'
a = pickle.load(open(P % 'Task210_PancreasT1MRI', 'rb'))['plans_per_stage'][0]
b = pickle.load(open(P % 'Task211_PancreasT1MRI_AnatPrior', 'rb'))['plans_per_stage'][0]
keys = ['patch_size', 'batch_size', 'current_spacing', 'num_pool_per_axis']
for k in keys:
    print(k, a[k], b[k])
sys.exit(0 if all(str(a[k]) == str(b[k]) for k in keys) else 1)
EOF
cp $R/nnunet_train/preprocessed/Task210_PancreasT1MRI/splits_final.pkl $R/nnunet_train/preprocessed/Task211_PancreasT1MRI_AnatPrior/splits_final.pkl
log "step3 done: plans match Task210, fold-0 split copied"

# 4) train
GPU=$(wait_gpu); log "step4 training nnUNetTrainerV2_600ep on Task211, GPU $GPU"
bash $R/scripts/train_run.sh nnUNetTrainerV2_600ep 211 $GPU > $A/logs/train_anat_prior.log 2>&1
grep -q "TRAIN_EXIT=0" $A/logs/train_anat_prior.log || fail "training did not exit cleanly (see logs/train_anat_prior.log)"

# 5) compare
python $R/scripts/anat_eval_compare.py > $A/logs/compare.log 2>&1 || fail "comparison failed (see logs/compare.log)"
log "PIPELINE_DONE (see $A/result_compare.json)"
touch $A/PIPELINE_DONE
