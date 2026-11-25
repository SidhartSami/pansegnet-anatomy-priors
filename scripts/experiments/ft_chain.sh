#!/bin/bash
# Experiment 4: 3-fold few-shot fine-tuning chain (GPU 1 only), then internal-cohort inference with each fold model to check for forgetting.
source /raid2/sidhart/pansegnet/scripts/train_env.sh
R=/raid2/sidhart/pansegnet
export CUDA_VISIBLE_DEVICES=1 nnUNet_n_proc_DA=4 FT_SEED=12345
export RESULTS_FOLDER=$R/runs_results/ft216
mkdir -p $RESULTS_FOLDER $R/runs_logs/ft216
W=$R/nnunet_train/results/nnUNet/3d_fullres/Task210_PancreasT1MRI/nnTransUNetTrainerV2__nnUNetPlansv2.1/fold_0/model_final_checkpoint.model
for k in 0 1 2; do
  echo "$(date -u +%FT%TZ) start fold $k" >> $R/runs_logs/ft216/chain.log
  nnUNet_train 3d_fullres nnTransUNetTrainerV2_FineTune 216 $k -pretrained_weights $W > $R/runs_logs/ft216/train_fold$k.log 2>&1
  echo "$(date -u +%FT%TZ) end fold $k exit=$?" >> $R/runs_logs/ft216/chain.log
  od=$R/runs_results/ft216_int/fold$k; mkdir -p $od
  nnUNet_predict -i $R/predictions/ablation/imagesVal -o $od -t 216 -m 3d_fullres -f $k -tr nnTransUNetTrainerV2_FineTune -chk model_final_checkpoint >> $R/runs_logs/ft216/pred_int_fold$k.log 2>&1
  echo "$(date -u +%FT%TZ) int pred fold $k done" >> $R/runs_logs/ft216/chain.log
done
touch $R/runs_logs/ft216/FINISHED
