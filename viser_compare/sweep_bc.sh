#!/bin/bash
# BC calibration sweep in variant A: 3 tasks x history {0,8} x demos {50,200,1000}, 6 queues (3 per GPU on GPUs 2, 3).
# Each queue runs one task/history combo over all demo counts, rotated so a GPU holds at most ~one 1000-demo dataset.
cd "$(dirname "$0")"
mkdir -p rl_runs/fp/logs
combos=("PickCube 0" "PickCube 8" "StackCube 0" "StackCube 8" "PullCubeTool 0" "PullCubeTool 8")
for q in 0 1 2 3 4 5; do
  read t h <<< "${combos[$q]}"
  r=$((q / 2)); ds=(50 200 1000); order=("${ds[@]:$r}" "${ds[@]:0:$r}")
  (for d in "${order[@]}"; do
     n=${t}_bc_d${d}_h${h}_s0
     ${DRY:+echo} env CUDA_VISIBLE_DEVICES=$((2 + q % 2)) conda run --no-capture-output -n maniskill python train_bc.py $t-v1 --demos $d \
       --history $h --steps 50000 --eval-every 5000 --eval-episodes 100 --eval-envs 50 --name $n \
       > ${DRY:-rl_runs/fp/logs/$n.log} 2>&1
   done) &
done
wait
