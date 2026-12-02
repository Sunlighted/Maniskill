#!/bin/bash
# Sim-vs-real 2x2 figure (one column of a two-column paper). Needs one GPU (~2 GB) and the VISER repo at
# ~/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation (G+ shader).
# Usage: CUDA_VISIBLE_DEVICES=0 bash scratch/make_fig.sh [out_dir]
set -e
cd "$(dirname "$0")/.."
OUT=${1:-fig_out}; mkdir -p $OUT
for t in InsertKey-v1 BalanceBar-v1 SlidePuck-v1 PlaceFragile-v1; do
  python scratch/fig_states.py $t $OUT/$t.pkl &
done; wait
python scratch/fig_render.py A $OUT $OUT
python scratch/fig_render.py G+ $OUT $OUT   # one ray-traced variant per process
python scratch/fig_compose.py $OUT $OUT/sim_vs_real --real-label "Real"
