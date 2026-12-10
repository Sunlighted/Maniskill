#!/bin/bash
# Our method, stage 2 for a list of cells of one task, one after the other on one GPU (waits for the stage-1 base
# and each cell's calibration). Usage: ours_stage2.sh <Task> <GPU> <cell>... [-- extra train_ours.py args]
# -> rl_runs/fp/<Task>_ours_residual_<cell>_d<D>_h0_s0/{last.pt,done}; evaluate with gap_runner.py --methods ours
cd "$(dirname "$0")"
T=$1; GPU=$2; shift 2
cells=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do cells+=("$1"); shift; done; shift
declare -A D=([PickCube]=50 [StackCube]=200 [PullCubeTool]=50)
BASE=rl_runs/fp/${T}_distillours_n1000_d${D[$T]}_h0_s0/ckpt_120000.pt
until [ -f $BASE ]; do sleep 60; done
mkdir -p rl_runs/fp/logs
for c in "${cells[@]}"; do
  t=${c/:/}
  [ -f rl_runs/fp/${T}_ours_residual_${t}_d${D[$T]}_h0_s0/done ] && continue
  until grep -q identified_Tp rl_runs/ours/calib/${T}_$t.json 2>/dev/null; do sleep 60; done  # final calibration
  CUDA_VISIBLE_DEVICES=$GPU ~/anaconda3/envs/maniskill/bin/python train_ours.py $T $c "$@" \
    > rl_runs/fp/logs/${T}_ours_residual_$t.log 2>&1 || echo "FAILED $T $c"
done
