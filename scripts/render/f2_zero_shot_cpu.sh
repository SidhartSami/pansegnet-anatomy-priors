#!/usr/bin/env bash
# F2 (zero-shot detectability), reduced CPU-only variant used when no GPU is idle: PanSegNet only, the first N=6 cases, image sets
# real (positive control), unconstrained, calibrated_v1, v2_1. INFERENCE ONLY, mirror TTA disabled. Nothing is trained.
R=/raid2/sidhart/pansegnet; E=$R/f2_zero_shot; N=${1:-6}; LOG=$E/zero_shot_cpu.log
log() { echo "[$(date -Is)] $*" | tee -a $LOG; }
source $R/scripts/train_env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
TR=nnTransUNetTrainerV2
mkdir -p $E/results_cpu $E/labels_n
rm -rf $E/labels_n/*; for f in $(ls $E/real/imagesTs | sort | head -n $N); do c=${f%_0000.nii.gz}; ln -s $E/labels24/$c.nii.gz $E/labels_n/$c.nii.gz; done
for MODE in real v2_1 unconstrained calibrated_v1; do
  IN=$E/${MODE}_n/imagesTs; rm -rf $E/${MODE}_n; mkdir -p $IN
  for f in $(ls $E/$MODE/imagesTs | sort | head -n $N); do ln -s $(readlink -f $E/$MODE/imagesTs/$f) $IN/$f; done
  OUT=$E/predictions_cpu/$TR/$MODE; mkdir -p $OUT
  log "predict (CPU, no TTA) $TR $MODE n=$N"
  nice -n 10 nnUNet_predict -i $IN -o $OUT -t 210 -m 3d_fullres -f 0 -tr $TR --disable_tta --num_threads_preprocessing 1 --num_threads_nifti_save 1 >> $E/predict_cpu_${MODE}.log 2>&1 || { log "PREDICT_FAILED $MODE"; exit 1; }
  python $R/scripts/evaluate_predictions.py $OUT $E/labels_n $E/results_cpu/${TR}_${MODE}.csv >> $E/eval_cpu_${MODE}.log 2>&1 || { log "EVAL_FAILED $MODE"; exit 1; }
  log "done $MODE"
done
log "ZERO_SHOT_CPU_DONE"
touch $E/ZERO_SHOT_CPU_DONE
