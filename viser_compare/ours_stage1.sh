#!/bin/bash
# Our method, stage 1 (coverage of Z and rho_0, one base policy per task, no real data): human-oracle demos with a
# broad spawn-scale DR (rho ~ U[0.8, 2.2]), rendered with dr.py visual DR, distilled into the SFT policy (frozen in
# stage 2). Usage: ours_stage1.sh <Task> <GPU>   ->  rl_runs/fp/<Task>_distillours_n1000_d<D>_h0_s0/ckpt_120000.pt
set -e
cd "$(dirname "$0")"
T=$1; GPU=$2
PY=~/anaconda3/envs/maniskill/bin/python
declare -A D=([PickCube]=50 [StackCube]=200 [PullCubeTool]=50)
DIR=demos_ours/train/${T}Daily-v1
mkdir -p demos_ours/logs
export CUDA_VISIBLE_DEVICES=$GPU
[ -f $DIR/trajectory.state.pd_ee_delta_pose.json ] || \
  $PY collect_human.py $T-v1 --episodes 1000 --num-envs 250 --seed 1 --p-mistake 0 --success-only --rho 0.8 2.2 \
    --out demos_ours/train > demos_ours/logs/${T}_collect.log 2>&1
[ -f $DIR/obs_A.h5 ] || \
  $PY render_dataset.py $DIR/trajectory.state.pd_ee_delta_pose.h5 --dr-visual --num-envs 100 \
    > demos_ours/logs/${T}_render.log 2>&1
$PY train_bc.py $T-v1 --init rl_runs/fp/${T}_bc_d${D[$T]}_h0_s0/ckpt_50000.pt --demos 1000 --steps 120000 --lr 1e-4 \
  --eval-every 20000 --no-pin --demo-root demos_ours > rl_runs/fp/logs/${T}_distillours.log 2>&1
