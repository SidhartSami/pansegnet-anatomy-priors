#!/usr/bin/env bash
# F2 (zero-shot detectability), step 2: INFERENCE ONLY (no training). Runs the already-trained PanSegNet and nnU-Net 600 on the real images
# (positive control) and on synthetic images rendered from TRAINING-fold labels. Mirror TTA is disabled to keep this short (stated in the report).
# The GPU is used only if one is truly idle (memory.used <= 1000 MiB).
R=/raid2/sidhart/pansegnet; E=$R/f2_zero_shot; LOG=$E/zero_shot.log
log() { echo "[$(date -Is)] $*" | tee -a $LOG; }
source $R/scripts/train_env.sh
GPU=""
for i in 1 0; do U=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$U" -le 1000 ]; then GPU=$i; break; fi; done
[ -z "$GPU" ] && { log "NO_IDLE_GPU: not running"; exit 2; }
export CUDA_VISIBLE_DEVICES=$GPU; log "inference on GPU $GPU"
mkdir -p $E/results
for TR in nnTransUNetTrainerV2 nnUNetTrainerV2_600ep; do
  for MODE in real unconstrained calibrated_v1 v2 v2_1; do
    OUT=$E/predictions/$TR/$MODE; mkdir -p $OUT
    log "predict $TR $MODE"
    nnUNet_predict -i $E/$MODE/imagesTs -o $OUT -t 210 -m 3d_fullres -f 0 -tr $TR --disable_tta >> $E/predict_${TR}_${MODE}.log 2>&1 || { log "PREDICT_FAILED $TR $MODE"; exit 1; }
    python $R/scripts/evaluate_predictions.py $OUT $E/labels24 $E/results/${TR}_${MODE}.csv >> $E/eval_${TR}_${MODE}.log 2>&1 || { log "EVAL_FAILED $TR $MODE"; exit 1; }
  done
done
log "ZERO_SHOT_DONE"
touch $E/ZERO_SHOT_DONE
