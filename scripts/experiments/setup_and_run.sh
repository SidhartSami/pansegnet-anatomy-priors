#!/bin/bash
# Builds Tasks 216-218, preprocesses 216 with the baseline's plans, then starts the learning-curve runs and the 3-fold few-shot fine-tuning chain on GPU 1 (GPU 0 never used).
source /raid2/sidhart/pansegnet/scripts/train_env.sh
R=/raid2/sidhart/pansegnet; L=$R/exp_setup.log; cd $R
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
python scripts/make_tasks_216_218.py >> $L 2>&1 || { log FAIL_MAKE; exit 1; }
nice -n 10 nnUNet_plan_and_preprocess -t 216 -pl2d None -tl 6 -tf 6 -no_pp >> $L 2>&1 || { log FAIL_PLAN; exit 1; }
nice -n 10 python scripts/replan_task.py Task216_PancreasT1MRI_ExtGT > replan216.log 2>&1
grep -q REPLAN_DONE replan216.log || { log FAIL_REPLAN; exit 1; }
grep -q False replan216.log && { log FAIL_PLANS_DIFFER; exit 1; }
cp $R/ft_splits_final.pkl $R/nnunet_train/preprocessed/Task216_PancreasT1MRI_ExtGT/splits_final.pkl
log "setup done"
tmux new-session -d -s run-lc25 "source $R/scripts/train_env.sh; export RUN_LIMIT_H=60; cd $R/f3; python run_supervisor.py lc25 nnTransUNetTrainerV2_Seeded 217 Task217_PancreasT1MRI_LC25 BASE_SEED=12345 nnUNet_n_proc_DA=4 > $R/runs_logs/lc25_stdout.log 2>&1"
tmux new-session -d -s run-lc50 "source $R/scripts/train_env.sh; export RUN_LIMIT_H=60; cd $R/f3; python run_supervisor.py lc50 nnTransUNetTrainerV2_Seeded 218 Task218_PancreasT1MRI_LC50 BASE_SEED=12345 nnUNet_n_proc_DA=4 > $R/runs_logs/lc50_stdout.log 2>&1"
log "launched lc25 lc50"
tmux new-session -d -s run-ft "bash $R/scripts/ft_chain.sh"
log "launched ft chain"
