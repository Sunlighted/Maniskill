# Running the baselines and ablations (BASELINES.md) on another machine

Everything goes through `run_baselines.sh <step> <Task> <GPU> [cells ...]`, which calls the scripts listed below.
- Each step skips outputs that already exist, so an interrupted step can simply be re-run.
- Logs: `rl_runs/fp/logs/baselines/`.
- Tasks: `PickCube StackCube PullCubeTool`.
- Cells (default): `A`, 12 physical cells (`rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5 delay:2 delay:4 gain:0.7 gain:1.5 tol:1.5 tol:2.5`), and `Z1 Z2 Z3` (`ZG=1` adds the ray-traced `G`).
- Steps that only make sense for physical cells drop the Z cells by themselves.

## 0. What has to be on the machine

| Needed | Where | How |
|---|---|---|
| SFT policies | `rl_runs/fp/<T>_bc_d<D>_h0_s0/ckpt_50000.pt` | copy |
| offline-distill policies (C1 init) | `rl_runs/fp/<T>_distill_n1000_d<D>_h0_s0/ckpt_120000.pt` | copy |
| our stage-1 policies (A5, B1, B2, D2, ablations) | `rl_runs/fp/<T>_distillours_n1000_d<D>_h0_s0/ckpt_120000.pt` | copy (or `ours_stage1.sh`) |
| oracle demos (C1) | `demos_human/train/<T>Daily-v1/` | copy |
| real data, 10 β episodes per cell | `rl_runs/ours/real/<T>_<cell>.pkl` | copy (small) or `run_baselines.sh real` |
| our calibrations (ablations reuse ρ / T_c / R; B4 keeps Z / ρ / R) | `rl_runs/ours/calib/` | copy (every physical cell, before `b4`) |
| assets | `assets_ycb16k/`, `assets_tex/`, `assets_hdr/` (`assets_dr/` is regenerated) | copy |

D = 50 (PickCube), 200 (StackCube), 50 (PullCubeTool). Environment: conda `maniskill`. If it lives elsewhere, set `PY=/path/to/python`.

## 1. Shared data (every task)

```bash
./run_baselines.sh images <T> <GPU>   # β's 10 real episodes with images in the cell's variant -> demos_real/<T>_<cell>/,
                                      #   rl_runs/ours/real/<T>_<cell>.images.pkl   (needed by B1 B2 C1 C2)
./run_baselines.sh full   <T> <GPU>   # the same episodes with the full sim state per step -> rl_runs/ours/real/<T>_<cell>.full.pkl
                                      #   (B4 only; physical cells; Z cells use A's)
./run_baselines.sh refs   <T> <GPU>   # D1 β and D3 privileged oracle on the 50 eval seeds -> rl_runs/ours/ref.csv
```
- `images`: about 1 min per cell, rasterized.
- The image episodes are the same seeds, β and perception draws as the `.pkl` episodes. Checked on PickCube mass:5: identical lengths and initial states, actions equal to within 3e-5.
- `full`: about 20 s per cell. The episodes are identical to the `.pkl` ones (checked on PickCube mass:5 and delay:4: same lengths, identical actions).

## 2. Baselines

| Step | Baseline | What it runs | Runs | Approx. GPU-h |
|---|---|---|---|---|
| `a2` | A2 DR(prior) + offline distill. | `collect_human.py --dr-prior` (1000 demos, every ξ ~ `dr.PRIOR`, delay/gain applied, commanded actions stored) → `render_dataset.py --dr-visual` → `train_bc.py --init SFT --demo-root demos_dr` (120k) | 1 / task | 2.5 |
| `a4` | A4 DR(prior) + residual | `train_ours.py <T> prior --calib prior --base dr --lambda-u 0 --prefix dr`, on A2's policy | 1 / task | 2–3 |
| `a5` | A5 SPiDR-style (ours without calibration) | `train_ours.py <T> prior --calib prior --prefix spidr` (stage-1 base, υ under the prior) | 1 / task | 3 |
| `a6` | A6 RMA | `train_rma.py <T>`: phase 1 (200 it) residual actor on z = μ(true ξ), phase 2 (50 it) φ(history) → z, on A2's policy | 1 / task | 3.5 |
| `a7` | A7 Object-Centric Residual RL | `train_ours.py <T> nominal --calib nominal --base sft --visual none --lambda-u 0 --residual-obs objpose --prefix ocres` | 1 / task | 2.5 |
| `b1` | B1 point SysID of ξ_all | `bl_sysid.py` (CMA-ES, 30 gen × 16) → `train_ours.py --calib-dir rl_runs/ours/calib_sysid --prefix sysid --lambda-u 0` | per cell (16) | 0.5 + 2.5 |
| `b2` | B2 BayesSim | `bl_bayessim.py` (1000 simulated 10-episode β datasets per task, MDN, posterior per cell) → `train_ours.py --calib-dir rl_runs/ours/calib_bayessim --prefix bayessim` | per cell (16) | 1.5 / task + 3 / cell |
| `b4` | B4 E-DROPO | `bl_dropo.py` (CMA-ES on (μ, σ) of the 6 T parameters, 40 gen × 12 candidates × 8 sims, full real states) → `train_ours.py --calib-dir rl_runs/ours/calib_dropo --prefix dropo` | per physical cell (13) | 0.2 + 3 |
| `b3` | B3 ASID | `bl_asid.py explore` (per task) / `collect` / `sysid` (per cell) → `train_ours.py --calib-dir rl_runs/ours/calib_asid --prefix asid --base sft --visual none --lambda-u 0` | per physical cell (13) | 0.2 + 2.5 |
| `c1` | C1 sim + real co-training | `train_bc.py --init distill_n1000 --cotrain demos_real/<T>_<cell> --cotrain-ratio 0.25 --steps 30000` | per cell (16) | 0.5 |
| `c2` | C2 RL-Co | `train_fpo.py --sft <C1 ckpt> --sft-data demos_real/<T>_<cell> --sft-coef 0.2 --iters 100` (FPO++ hyper-parameters of the FPO++ row) | per cell (16) | 4.5 |
| `c3` | C3 VLaRL | `bl_vla_residual.py <T> <cell>` (latent mapper, Sinkhorn OT, ~1 min) → `train_ours.py <T> <cell> --calib nominal --base sft --visual none --lambda-u 0 --mapper rl_runs/ours/vlarl/<T>_<cell>.mapper.pt --prefix vlarl` | per cell (16) | 2.5 |
| `d2` | D2 ours with the true ξ | `make_true_calib.py` → `train_ours.py --calib-dir rl_runs/ours/calib_true --prefix true --lambda-u 0` | per physical cell (13) | 2.5 |

Required order:
- `a2` before `a4` and `a6`.
- `images` before `b1`, `b2`, `c1`, `c3`.
- `c1` before `c2`.
- `full` and our calibration of the cell (`calibrate.py`, `rl_runs/ours/calib/<T>_<cell>.json`) before `b4`.

The rest is independent. Several steps can share one GPU (a stage-2 run uses about 6 GB).

Example: one task on four GPUs.
```bash
T=PickCube
./run_baselines.sh images $T 0 && ./run_baselines.sh refs $T 0
./run_baselines.sh a2 $T 0 && ./run_baselines.sh a4 $T 0 && ./run_baselines.sh a6 $T 0 &
./run_baselines.sh a5 $T 1 && ./run_baselines.sh d2 $T 1 &
./run_baselines.sh b1 $T 2 && ./run_baselines.sh b3 $T 2 &
./run_baselines.sh b2 $T 3 && ./run_baselines.sh c1 $T 3 && ./run_baselines.sh c2 $T 3 &
# the three added baselines
./run_baselines.sh a7 $T 0 &
./run_baselines.sh full $T 1 && ./run_baselines.sh b4 $T 1 &
./run_baselines.sh c3 $T 2 &
```
To run only some cells, pass them at the end, e.g. `./run_baselines.sh b1 PickCube 2 A mass:5 delay:4 Z1`.

Cost-saving subset: run B1/B2/B3/B4/C2/C3/D2 only on the larger magnitude of each axis, i.e. `A rho:2 friction:0.25 mass:5 delay:4 gain:1.5 tol:2.5 Z1 Z3` (8 cells).

## 3. Ablations of ours (separate table)

```bash
./run_baselines.sh abl_calib <T> <GPU>               # calibrate.py --redo-tp --no-priority / --no-ident -> calib_noprio/, calib_noident/
./run_baselines.sh abl_train <T> <GPU>               # ABL="noprio noident nou nokl s2only" (default: all)
```

| Ablation | Run prefix | Change |
|---|---|---|
| w/o priority | `ours_noprio` | every T_p parameter gets a replay posterior |
| w/o identifiability test | `ours_noident` | bootstrap posterior used even when not identifiable |
| w/o υ penalty | `ours_nou` | `--lambda-u 0` |
| w/o KL | `ours_nokl` | `--res-l2 0` |
| stage 2 only | `ours_s2only` | SFT base, `--visual none`: the SFT encoder fails under visual DR, so the Z cells show what stage 1 adds |
| stage 1 only | `distillours_n1000` | the stage-1 policy itself, no training (one per task) |

## 4. Evaluation and tables

```bash
GPUS="0 1 2 3" ./run_baselines.sh eval - -     # gap_runner.py over every baseline (waits for unfinished runs)
python gap_runner.py --gpus 0 1 2 3 --z skip --methods ours_noprio ours_noident ours_nou ours_nokl ours_s2only distillours_n1000
python make_gap_table.py --rows baselines --format md --avg        # (also: --metric gap, --format latex, per task without --avg)
python make_gap_table.py --rows ablations --format md --avg
```
- 50 episodes per cell at EVAL_SEED. Each result is appended to `rl_runs/fp/unified_eval.csv`.
- The tables read that file and `rl_runs/ours/ref.csv` (D1/D3).
- Per-cell methods are evaluated in their own cell. ours, D2, ASID, E-DROPO and the ablations use their A-cell policy for the Z cells (nominal physics, same real data). B1, B2, C1, C2 and C3 have a policy for every Z cell (they use that cell's images). A7 has one policy per task.
- To evaluate the ray-traced G column as well: `ZG=1` in the training steps, then `gap_runner.py --z last`.

## 5. Implementation notes (design choices to be aware of)

**A2**
- The demos are success-only. They are biased towards the easier ξ of the prior, which is inherent to DR demos.

**A4 / A6 base**
- A4 and A6 start from A2's policy. The plain SFT encoder never saw visual DR: the residual on SFT scored 0.00 in the prior-DR sim, so with the sparse reward it gets no learning signal.

**A6 (RMA)**
- ξ = friction, mass, restitution, finger, delay, gain, ρ, tol, each normalized to [-1, 1] over the prior.
- History = the last 6 decisions (48 control steps) of normalized proprio and executed chunks.
- `unified_eval` loads `_rma_` runs with φ; no ξ is used at test time.

**B1 / B2: ξ_all**
- ξ_all = `dr.PRIOR` plus the parametric visual space `dr.VIS_PARAMS`: ambient, light intensity, warm/cold tint, table/object/floor texture-bank id, env map, cable radius.
- The nominal visual values render variant A exactly (checked: mean abs pixel difference 0.5/255 against the real A image, the rest is perception noise of the initial pose).
- Texture ids are categorical. CMA-ES rounds them and the MDN treats them as ordinal, a known weakness of "one estimator for everything".

**B1**
- Each term (TCP replay, object replay, ρ NLL, R NLL, image-feature distance) is divided by its median in the first generation.
- The result is a single simulator: point mass for every parameter, no DR, λ_u = 0.

**B2**
- The datasets are β under ξ ~ prior. Its noisy perception and stopping at first success are as in the real data.
- Statistics: action/TCP cross-correlation at lags 0–5 plus the motion gain; length, success, retries; spawn offsets; object displacements; success margins; 8-D PCA of the mean frame-0 SFT features.
- MDN: 6 components. The posterior is factorized into per-parameter histograms on the prior grids, the format `dr.py` uses.

**B3 (ASID)**
- Exploration = a 5-D push / grasp-lift-shake-drop primitive, chosen by CEM to minimize tr(I⁻¹) (A-optimal, as ASID). I = JᵀJ of the forward-difference sensitivities of the logged TCP trajectory and the final object pose to (friction, mass, restitution, finger, delay, gain) at the nominal values.
- ASID trains an RL exploration policy. With 5 primitive parameters, CEM is the direct equivalent.
- SysID = CMA-ES on the replay discrepancy of its 10 episodes.
- Training uses the SFT base without visual DR. ASID has no mechanism for Z, ρ or R.

**C1**
- Co-training continues the offline-distilled policy (same 1000 sim demos) for 30k steps, with 25% real samples per batch (`RATIO=...` overrides).
- Only successful real episodes are used (`--cotrain-all` keeps all). A cell where β never succeeds has no real data, so C1 equals sim-only fine-tuning there.

**C2**
- 100 FPO++ iterations instead of the FPO++ row's 350 (budget: per cell). Set `FPO_ITERS` to change it.

**A7 (Object-Centric Residual RL)**
- Residual actor input: every task object's position (×10) and quaternion, the goal position (PickCube), normalized proprio, the base chunk. No images.
- Training noise (paper, Eq. 4–5): per-episode level σ ~ U(0, 5 mm) / U(0, 0.1 rad), per-decision uniform noise, pose dropout 0.1 (poses zeroed).
- Evaluation (`unified_eval`, and the in-training monitor): poses from β's perception model (`collect_real.Perception`), so pose-estimation errors at test time are included.
- Nominal sim, SFT base, sparse reward, privileged critic, λ_u = 0.

**B4 (E-DROPO)**
- Data: the full real state at every step (DROPO's assumption; privileged, calibration only).
- Likelihood: windows of 8 control steps. The sim is set to the real state at the window start, with the delay buffer filled with the real commanded actions before it. The real state at the window end is scored under a diagonal Gaussian over K = 8 sims (sample variance + (0.1 unit)² floor). Units: object position cm, quaternion ×100, robot qpos ×100 rad.
- Checked on PickCube: the likelihood peaks at the true value (mass:5: true 6.5, nominal −35.6, mass 2 −14.1; delay:4: true −47, nominal −1.4e5, delay 2 −5.0e4).
- E-DROPO entropy bonus β = 0.002 on the per-window mean log-likelihood (Fickinger et al. v1 do not say whether β multiplies the sum or the mean). `--beta 0` gives plain DROPO.
- The result = our calibration json of the cell with the 6 dynamics marginals replaced. Stage 2 is ours (υ under that p(ξ)).
- The K samples are 4 antithetic pairs fixed for the whole run (common random numbers). With fresh samples every generation the objective was too noisy: on PickCube delay:4 CMA-ES ended at delay 5, gain 1.9.
- Full-size check on PickCube (40 gen, ~12 min per cell, ~17 s per generation on one GPU):
  - delay:4 → delay 4 (σ 0.02), gain 1.01 (σ 0.01); friction / restitution stay wide; mass collapses to 0.78 (σ 0.06; true 1).
  - mass:5 → mass 3.9 (wide, σ 0.43), delay 0, gain 0.97; friction stays wide; finger friction collapses to the bound 2.0 (σ 0.01; true 1).
  - So E-DROPO identifies the controller and partly the mass, and collapses some unidentifiable parameters to wrong values. This is the variance-collapse behavior our identifiability test is meant to avoid; it is a talking point for the comparison.

**C3 (VLaRL)**
- Mapper M(f) = f + s·MLP(f), s = 0 at init, on the SFT encoder features (512-D). Loss: Sinkhorn divergence (ε 0.05, 50 iterations, minibatches of 512) with the progress term 0.5 (τ_sim − τ_real)², features scaled by the real features' spread.
- Sim counterpart = the real commanded actions replayed open loop in the nominal sim from the perceived initial states, rendered in A.
- Training: mapped features feed the base and the residual; deployment: raw features (unified_eval treats C3 as a plain residual).
- On PickCube mass:5 (A images, physics differs): divergence 2.39 → 1.11 after 600 steps; the real-vs-real floor of two halves is 1.21, so with 10 episodes the mapper can overfit the real samples. Kept as in the paper.

**D2**
- Point masses at the true values. ρ0 gets our coverage rule applied to the true scale.

**Smoke-tested here** (tiny sizes, PickCube): `collect_real --images`, `collect_human --dr-prior` + `render_dataset --dr-visual`, `bl_sysid`, `bl_bayessim`, `bl_asid` (explore / collect / sysid), `train_ours` with `--calib prior`, `--calib-dir calib_sysid` (parametric visual DR) and the υ fit under the prior, `train_rma` (both phases), `train_bc --cotrain`, `train_fpo --sft-data`, `make_true_calib`; v4: `collect_real --full-state`, `bl_dropo` (likelihood check, CMA-ES at full size), `train_ours --residual-obs objpose` (A7) and `--mapper` (C3) for a few iterations, `bl_vla_residual` (mapper), `unified_eval` on the A7 (Z1, rho:2) and C3 (mass:5) checkpoints. The full-size runs were not run here.
