#!/bin/bash
# Motion-planner demos for offline distillation without any recovery behavior ("pure planning"), in the format of
# demos_human: 1) daily_mp.py (pd_joint_pos, CPU, successful plans only), 2) daily_replay.py conversion to
# pd_ee_delta_pose, 3) prep_mp_demos.py (cut at the first success, <= MAX_STEPS, 1000 episodes), 4) render_dataset.py.
# Usage: make_mp_demos.sh <Task> <GPU> [plans] [cpu procs]   (the planner workers hang without a visible GPU)
# Writes demos_mp/raw/<Task>Daily-v1/motionplanning/ and demos_mp/train/<Task>Daily-v1/{trajectory...,obs_A.h5}
set -e
cd /home/Chenyang/ManiSkill/viser_compare
T=$1; GPU=$2; N=${3:-1300}; P=${4:-10}
ENV=${T}Daily-v1
MP=/home/Chenyang/anaconda3/envs/maniskill_mp/bin/python
PY=/home/Chenyang/anaconda3/envs/maniskill/bin/python
RAW=demos_mp/raw/$ENV/motionplanning
mkdir -p demos_mp/logs
echo "$(date '+%T') $T: plan $N"
CUDA_VISIBLE_DEVICES=$GPU $MP daily_mp.py -e $ENV -n $N --only-count-success --num-procs $P -b cpu \
  --record-dir demos_mp/raw --traj-name trajectory > demos_mp/logs/gen_$T.log 2>&1
echo "$(date '+%T') $T: convert"
CUDA_VISIBLE_DEVICES=$GPU $MP daily_replay.py --traj-path $RAW/trajectory.h5 -c pd_ee_delta_pose -o state --save-traj \
  --num-envs $P -b cpu > demos_mp/logs/replay_$T.log 2>&1
echo "$(date '+%T') $T: prep"
$PY prep_mp_demos.py $ENV --episodes 1000
echo "$(date '+%T') $T: render"
CUDA_VISIBLE_DEVICES=$GPU $PY render_dataset.py demos_mp/train/$ENV/trajectory.state.pd_ee_delta_pose.h5 \
  > demos_mp/logs/render_$T.log 2>&1
echo "$(date '+%T') $T: done"
