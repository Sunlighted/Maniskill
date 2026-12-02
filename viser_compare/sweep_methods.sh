#!/bin/bash
# Method runs in variant A on the default SFT policy of each task (Markovian; demo count with SFT success in 20-60%).
# JOBS: "Task:method ..." (methods: rft succ recap dagger bon fpo reinflow qf3 dsrl residual); GPUS: GPUs to use;
# NQ: concurrent runs per GPU. A job may add a name tag and comma-separated extra args: Task:method[:tag[:args]].
# Example: JOBS="PickCube:fpo StackCube:fpo:aspo:--trust-region=aspo,--iters=150" GPUS="0 2" NQ=3 bash sweep_methods.sh
cd "$(dirname "$0")"
declare -A D=([PickCube]=50 [StackCube]=200 [PullCubeTool]=50)
read -ra jobs <<< "$JOBS"
read -ra gpus <<< "${GPUS:-0}"
NQ=${NQ:-3}
nq=$(( ${#gpus[@]} * NQ ))
for ((q=0; q<nq; q++)); do
  (for ((i=q; i<${#jobs[@]}; i+=nq)); do
     IFS=: read t m tag extra <<< "${jobs[$i]}"
     sft=rl_runs/fp/${t}_bc_d${D[$t]}_h0_s0/ckpt_50000.pt
     n=${t}_${m}${tag:+_$tag}_d${D[$t]}_h0_s0
     case $m in
       rft|succ|recap|dagger) cmd="train_iter.py $t-v1 --method $m --sft $sft" ;;
       dsrl|residual) cmd="train_rl.py $t-v1 --method $m --sft $sft" ;;
       *) cmd="train_$m.py $t-v1 --sft $sft" ;;
     esac
     CUDA_VISIBLE_DEVICES=${gpus[$((q % ${#gpus[@]}))]} conda run --no-capture-output -n maniskill python $cmd ${extra//,/ } --name $n \
       > rl_runs/fp/logs/$n.log 2>&1
   done) &
done
wait
