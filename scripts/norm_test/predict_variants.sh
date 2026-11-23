#!/bin/bash
# baseline PanSegNet (final checkpoint, mirror TTA) on the normalised images; GPU 1 only
source /raid2/sidhart/pansegnet/scripts/train_env.sh
export CUDA_VISIBLE_DEVICES=1 nnUNet_n_proc_DA=6
R=/raid2/sidhart/pansegnet; N=$R/normtest
until [ -f $N/prep.done ]; do sleep 30; done
for v in n4 n4hm; do for s in val NWU AHN MCA; do
  od=$N/pred/$v/$s; mkdir -p $od
  RESULTS_FOLDER=$R/nnunet_train/results nnUNet_predict -i $N/images/$v/$s -o $od -t 210 -m 3d_fullres -f 0 -tr nnTransUNetTrainerV2 -chk model_final_checkpoint >> $N/predict.log 2>&1
done; done
touch $N/predict.done
