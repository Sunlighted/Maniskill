#!/bin/bash
# Baselines and ablations of BASELINES.md, one step at a time (BASELINES_RUN.md: order, cost, outputs).
# Usage: run_baselines.sh <step> <Task> <GPU> [cells ...]
#   steps: real images full refs | a2 a4 a5 a6 a7 | b1 b2 b3 b4 | c1 c2 c3 | d2 | abl_calib abl_train | eval
#   cells default: every cell of the step (CELLS below; steps that only make sense for physical cells skip Z cells)
# Every step skips work whose output already exists, so a step can be re-run after an interruption.
set -e
cd "$(dirname "$0")"
STEP=$1; T=$2; GPU=$3; shift 3 || true
PY=${PY:-~/anaconda3/envs/maniskill/bin/python}
export CUDA_VISIBLE_DEVICES=$GPU
declare -A D=([PickCube]=50 [StackCube]=200 [PullCubeTool]=50)
PHYS="A rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5 delay:2 delay:4 gain:0.7 gain:1.5 tol:1.5 tol:2.5"
ZC="Z1 Z2 Z3"  # G (ray traced) only with ZG=1
[ "${ZG:-0}" = 1 ] && ZC="$ZC G"
CELLS=${*:-"$PHYS $ZC"}
PCELLS=$(for c in $CELLS; do case $c in Z*|G*) ;; *) echo -n "$c ";; esac; done)
SFT=rl_runs/fp/${T}_bc_d${D[$T]}_h0_s0/ckpt_50000.pt
DISTILL=rl_runs/fp/${T}_distill_n1000_d${D[$T]}_h0_s0/ckpt_120000.pt
LOG=rl_runs/fp/logs/baselines; mkdir -p $LOG
tagof() { echo ${1//:/}; }
fin() { [ -f rl_runs/fp/$1/done ]; }
train() {  # train_ours.py wrapper: run name, then its arguments
  local name=$1; shift
  fin $name || $PY train_ours.py "$@" > $LOG/$name.log 2>&1
}

case $STEP in
real)    # beta's 10 real episodes per physical cell (our method's data; also B1 / B2 / D2 inputs)
  for c in $PCELLS; do [ -f rl_runs/ours/real/${T}_$(tagof $c).pkl ] || $PY collect_real.py $T $c; done ;;
images)  # the same episodes with images in the cell's variant (C1 / C2 / B1 / B2)
  for c in $CELLS; do [ -f rl_runs/ours/real/${T}_$(tagof $c).images.pkl ] || \
    $PY collect_real.py $T $c --images > $LOG/${T}_images_$(tagof $c).log 2>&1; done ;;
full)    # the same episodes with the full simulator state per step (B4 only: DROPO's assumption)
  for c in $PCELLS; do [ -f rl_runs/ours/real/${T}_$(tagof $c).full.pkl ] || \
    $PY collect_real.py $T $c --full-state > $LOG/${T}_full_$(tagof $c).log 2>&1; done ;;
refs)    # D1 beta / D3 privileged oracle on the 50 evaluation seeds (rl_runs/ours/ref.csv)
  for c in $PCELLS; do $PY collect_real.py $T $c --eval; $PY collect_real.py $T $c --eval --oracle; done ;;
a2)      # DR(prior) + offline distillation, one policy per task
  DIR=demos_dr/train/${T}Daily-v1; mkdir -p demos_dr/logs
  [ -f $DIR/trajectory.state.pd_ee_delta_pose.json ] || $PY collect_human.py $T-v1 --episodes 1000 --num-envs 250 \
    --seed 2 --p-mistake 0 --success-only --dr-prior --out demos_dr/train > demos_dr/logs/${T}_collect.log 2>&1
  [ -f $DIR/obs_A.h5 ] || $PY render_dataset.py $DIR/trajectory.state.pd_ee_delta_pose.h5 --dr-visual \
    --num-envs 100 > demos_dr/logs/${T}_render.log 2>&1
  [ -f rl_runs/fp/${T}_distilldr_n1000_d${D[$T]}_h0_s0/ckpt_120000.pt ] || $PY train_bc.py $T-v1 --init $SFT \
    --demos 1000 --steps 120000 --lr 1e-4 --eval-every 20000 --no-pin --demo-root demos_dr \
    > $LOG/${T}_distilldr.log 2>&1 ;;
a4)      # DR(prior) + residual RL on A2's DR policy (needs a2), no uncertainty penalty
  train ${T}_dr_residual_prior_d${D[$T]}_h0_s0 $T prior --calib prior --base dr --lambda-u 0 --prefix dr ;;
a5)      # SPiDR-style: our stages 1 + 2 without calibration (prior p(xi), uncertainty penalty under the prior)
  train ${T}_spidr_residual_prior_d${D[$T]}_h0_s0 $T prior --calib prior --prefix spidr ;;
a6)      # RMA on A2's DR policy (needs a2)
  fin ${T}_rma_d${D[$T]}_h0_s0 || $PY train_rma.py $T > $LOG/${T}_rma.log 2>&1 ;;
a7)      # Object-Centric Residual RL: frozen SFT + residual on noisy object poses, nominal sim; eval: beta's perception
  train ${T}_ocres_residual_nominal_d${D[$T]}_h0_s0 $T nominal --calib nominal --base sft --visual none --lambda-u 0 \
    --residual-obs objpose --prefix ocres ;;
b1)      # point SysID of xi_all (CMA-ES), then our stage 2 in that single simulator
  for c in $CELLS; do t=$(tagof $c)
    [ -f rl_runs/ours/calib_sysid/${T}_$t.json ] || $PY bl_sysid.py $T $c > $LOG/${T}_sysid_calib_$t.log 2>&1
    train ${T}_sysid_residual_${t}_d${D[$T]}_h0_s0 $T $c --calib-dir rl_runs/ours/calib_sysid --prefix sysid --lambda-u 0
  done ;;
b2)      # BayesSim posterior over xi_all, then our stage 2 under it
  $PY bl_bayessim.py $T $CELLS > $LOG/${T}_bayessim_calib.log 2>&1
  for c in $CELLS; do t=$(tagof $c)
    train ${T}_bayessim_residual_${t}_d${D[$T]}_h0_s0 $T $c --calib-dir rl_runs/ours/calib_bayessim --prefix bayessim
  done ;;
b3)      # ASID: exploration policy (per task), its own 10 real episodes, SysID of T_p / T_c, train in that sim
  [ -f rl_runs/ours/asid/${T}_explore.json ] || $PY bl_asid.py explore $T > $LOG/${T}_asid_explore.log 2>&1
  for c in $PCELLS; do t=$(tagof $c)
    [ -f rl_runs/ours/asid/real/${T}_$t.pkl ] || $PY bl_asid.py collect $T $c > $LOG/${T}_asid_collect_$t.log 2>&1
    [ -f rl_runs/ours/calib_asid/${T}_$t.json ] || $PY bl_asid.py sysid $T $c > $LOG/${T}_asid_sysid_$t.log 2>&1
    train ${T}_asid_residual_${t}_d${D[$T]}_h0_s0 $T $c --calib-dir rl_runs/ours/calib_asid --prefix asid --base sft \
      --visual none --lambda-u 0
  done ;;
b4)      # E-DROPO: offline DR of T from the full real states (needs full + our calibration of the cell), our stage 2
  for c in $PCELLS; do t=$(tagof $c)
    [ -f rl_runs/ours/calib_dropo/${T}_$t.json ] || $PY bl_dropo.py $T $c > $LOG/${T}_dropo_calib_$t.log 2>&1
    train ${T}_dropo_residual_${t}_d${D[$T]}_h0_s0 $T $c --calib-dir rl_runs/ours/calib_dropo --prefix dropo
  done ;;
c1)      # sim + real co-training: the offline-distilled policy, co-trained 30k steps with the cell's real episodes
  for c in $CELLS; do t=$(tagof $c)
    [ -f rl_runs/fp/${T}_cotrain_${t}_d${D[$T]}_h0_s0/ckpt_30000.pt ] || $PY train_bc.py $T-v1 --init $DISTILL \
      --demos 1000 --steps 30000 --lr 1e-4 --eval-every 10000 --no-pin --cotrain demos_real/${T}_$t \
      --cotrain-ratio ${RATIO:-0.25} > $LOG/${T}_cotrain_$t.log 2>&1
  done ;;
c2)      # RL-Co: C1's policy, FPO++ in the nominal sim + beta * flow-matching loss on the real episodes
  for c in $CELLS; do t=$(tagof $c)
    fin ${T}_rlco_${t}_d${D[$T]}_h0_s0 || $PY train_fpo.py $T-v1 \
      --sft rl_runs/fp/${T}_cotrain_${t}_d${D[$T]}_h0_s0/ckpt_30000.pt --sft-data demos_real/${T}_$t --sft-coef 0.2 \
      --iters ${FPO_ITERS:-100} --gae-lambda 0.5 --expl-noise 0.06 --eval-every 20 --eval-episodes 100 \
      > $LOG/${T}_rlco_$t.log 2>&1
  done ;;
c3)      # VLaRL: latent mapper from the cell's real images (needs images), residual on frozen SFT in the nominal sim
  for c in $CELLS; do t=$(tagof $c)
    [ -f rl_runs/ours/vlarl/${T}_$t.mapper.pt ] || $PY bl_vla_residual.py $T $c > $LOG/${T}_vlarl_mapper_$t.log 2>&1
    train ${T}_vlarl_residual_${t}_d${D[$T]}_h0_s0 $T $c --calib nominal --base sft --visual none --lambda-u 0 \
      --mapper rl_runs/ours/vlarl/${T}_$t.mapper.pt --prefix vlarl
  done ;;
d2)      # ours with the true xi (perfect calibration)
  $PY make_true_calib.py --tasks $T
  for c in $PCELLS; do t=$(tagof $c)
    train ${T}_true_residual_${t}_d${D[$T]}_h0_s0 $T $c --calib-dir rl_runs/ours/calib_true --prefix true --lambda-u 0
  done ;;
abl_calib)  # calibration ablations (reuse rho / T_c / R of our calibration, redo T_p)
  for c in $PCELLS; do t=$(tagof $c)
    [ -f rl_runs/ours/calib_noprio/${T}_$t.json ] || $PY calibrate.py $T $c --redo-tp --no-priority \
      --out-dir rl_runs/ours/calib_noprio > $LOG/${T}_calib_noprio_$t.log 2>&1
    [ -f rl_runs/ours/calib_noident/${T}_$t.json ] || $PY calibrate.py $T $c --redo-tp --no-ident \
      --out-dir rl_runs/ours/calib_noident > $LOG/${T}_calib_noident_$t.log 2>&1
  done ;;
abl_train)  # ablations of ours (ABL: which ones; default all)
  for c in $PCELLS; do t=$(tagof $c); n=d${D[$T]}_h0_s0
    for ab in ${ABL:-noprio noident nou nokl s2only}; do
      case $ab in
        noprio)  train ${T}_ours_noprio_residual_${t}_$n $T $c --calib-dir rl_runs/ours/calib_noprio --prefix ours_noprio ;;
        noident) train ${T}_ours_noident_residual_${t}_$n $T $c --calib-dir rl_runs/ours/calib_noident --prefix ours_noident ;;
        nou)     train ${T}_ours_nou_residual_${t}_$n $T $c --lambda-u 0 --prefix ours_nou ;;
        nokl)    train ${T}_ours_nokl_residual_${t}_$n $T $c --res-l2 0 --prefix ours_nokl ;;
        s2only)  train ${T}_ours_s2only_residual_${t}_$n $T $c --base sft --visual none --prefix ours_s2only ;;
      esac
    done
  done ;;
eval)    # the transfer-gap evaluation of every baseline (gap_runner waits for unfinished runs); T, GPU unused
  $PY gap_runner.py --gpus ${GPUS:-0 1 2 3} --z skip --methods ${METHODS:-distilldr_n1000 dr_residual_prior \
    spidr_residual_prior rma ocres_residual_nominal sysid bayessim asid dropo cotrain rlco vlarl true} ;;
*) echo "unknown step $STEP"; exit 1 ;;
esac
