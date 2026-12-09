#!/bin/bash
# Transfer-gap evaluation (paper Eq. 2) of the best checkpoint of every method, one gap axis at a time.
# Axes per task follow Table I of the draft. Non-visual gaps run in variant A; Z runs in G / G+ (slow ray tracing).
# Usage: CUDA_VISIBLE_DEVICES=0 ./gap_eval.sh <Task> [Z]     (Z: only the visual-gap evals)
set -e
cd "$(dirname "$0")"
T=$1
case $T in
  PickCube) D=50;
            GAPS="rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5 delay:2 delay:4 gain:0.7 gain:1.5 tol:1.5 tol:2.5";;
  StackCube) D=200;
            GAPS="rho:1.5 rho:2 delay:2 delay:4 gain:0.7 gain:1.5 tol:1.5 tol:2.5";;
  PullCubeTool) D=50;
            GAPS="rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5";;
esac
RUNS="${T}_bc_d${D}_h0_s0:ckpt_50000.pt ${T}_rft_r6_d${D}_h0_s0 ${T}_dagger_r12_d${D}_h0_s0
      ${T}_fpo_l05n06_d${D}_h0_s0 ${T}_residual_rs02en15_d${D}_h0_s0 ${T}_qf3_lb003_d${D}_h0_s0"
if [ "$2" == "Z" ]; then
  for V in G G+; do
    python diag/unified_eval.py $T $RUNS --variant $V --episodes ${EPISODES:-50} --modes ode
  done
else
  for G in $GAPS; do
    python diag/unified_eval.py $T $RUNS --gap $G --episodes ${EPISODES:-50} --modes ode
  done
fi
