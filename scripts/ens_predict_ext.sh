#!/bin/bash
# Softmax inference of the four trained models on the 72 labelled external cases (inference only; mirror TTA, final checkpoints). Sequential, GPU 1 only.
source /raid2/sidhart/pansegnet/scripts/train_env.sh
export CUDA_VISIBLE_DEVICES=1 nnUNet_n_proc_DA=8
R=/raid2/sidhart/pansegnet; OUT=$R/ens/ext; mkdir -p $OUT $R/ens/logs
L=$R/ens/logs/predict_ext.log
U=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "$U" -gt 1000 ]; then echo "GPU1 busy ($U MiB): not started" >> $L; exit 1; fi
run() { name=$1; task=$2; tr=$3; res=$4
  for G in NWU AHN MCA; do
    od=$OUT/$name/$G; mkdir -p $od; IN=$R/data/inference/t1/$G/imagesTs
    if [ "$(ls $od/*.npz 2>/dev/null | wc -l)" -ge "$(ls $IN | wc -l)" ]; then echo "skip $name $G" >> $L; continue; fi
    echo "$(date -u +%FT%TZ) start $name $G" >> $L
    RESULTS_FOLDER=$res nnUNet_predict -i $IN -o $od -t $task -m 3d_fullres -f 0 -tr $tr -chk model_final_checkpoint --save_npz >> $R/ens/logs/predict_ext_${name}_$G.log 2>&1
    echo "$(date -u +%FT%TZ) end $name $G exit=$? npz=$(ls $od/*.npz | wc -l)" >> $L
  done
}
RN=$R/nnunet_train/results
run panseg 210 nnTransUNetTrainerV2 $RN
run nnunet1000 210 nnUNetTrainerV2 $RN
run nnunet600 210 nnUNetTrainerV2_600ep $RN
run anatB 211 nnTransUNetTrainerV2_AnatPrior $R/anatprior_results/run1
echo "$(date -u +%FT%TZ) ALL DONE" >> $L; touch $R/ens/logs/predict_ext.done
