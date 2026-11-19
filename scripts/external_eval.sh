#!/usr/bin/env bash
# Phase 2: INFERENCE ONLY. Evaluate the three already-trained fold-0 models on the 72 labelled external T1 cases
# (NWU 30, AHN 17, MCA 25). External data is never used for training, model selection or hyperparameters.
# Uses default test-time augmentation and the final checkpoint (same as the internal validation numbers).
# Metrics come from the project's existing transparent evaluator (scripts/evaluate_predictions.py): Dice, HD95, ASSD, ...
R=/raid2/sidhart/pansegnet; E=$R/external_eval; mkdir -p $E/logs $E/predictions $E/results
LOG=$E/logs/external_eval.log
log() { echo "[$(date -Is)] $*" | tee -a $LOG; }
wait_gpu() {  # free = memory.used <= 1000 MiB (server rule); never share a part-used GPU
  while true; do
    for i in 1 0; do
      U=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      if [ "$U" -le 1000 ]; then echo $i; return; fi
    done
    sleep 60
  done
}
source $R/scripts/train_env.sh
GPU=$(wait_gpu); export CUDA_VISIBLE_DEVICES=$GPU; log "external evaluation on GPU $GPU"
for TR in nnTransUNetTrainerV2 nnUNetTrainerV2_600ep nnUNetTrainerV2; do
  for G in NWU AHN MCA; do
    OUT=$E/predictions/$TR/$G
    if [ "$(ls $OUT 2>/dev/null | grep -c 'nii.gz$')" -ge "$(ls $R/data/inference/t1/$G/imagesTs | wc -l)" ]; then log "skip $TR $G (done)"; else
      mkdir -p $OUT
      log "predict $TR $G"
      nnUNet_predict -i $R/data/inference/t1/$G/imagesTs -o $OUT -t 210 -m 3d_fullres -f 0 -tr $TR >> $E/logs/predict_${TR}_${G}.log 2>&1 || { log "PREDICT_FAILED $TR $G"; exit 1; }
    fi
    python $R/scripts/evaluate_predictions.py $OUT $R/data/inference/t1/$G/labels $E/results/${TR}_${G}.csv --crosscheck-medpy >> $E/logs/eval_${TR}_${G}.log 2>&1 || { log "EVAL_FAILED $TR $G"; exit 1; }
  done
done
log "EXTERNAL_EVAL_DONE"
touch $E/EXTERNAL_EVAL_DONE
