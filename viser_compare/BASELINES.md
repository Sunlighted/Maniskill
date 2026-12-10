# Baselines under the same setting as our method (v3: implemented 2026-12-10, how to run: BASELINES_RUN.md)

Setting shared by every method:
- Each benchmark cell (task × gap axis × magnitude) is one "real environment". The method is not told which axis is perturbed.
- A method that uses real data gets **10 episodes** in that environment. Each episode logs robot proprio, commanded actions, images, the final success label, and noisy object poses at the start and end.
  - The episodes come from β, the human-like scripted oracle planning from noisy perceived poses.
  - ASID is the exception: it collects its 10 episodes with its own exploration policy.
- Evaluation: 50 fresh seeds (EVAL_SEED), disjoint from the data seeds.
- Shared ingredients for all methods:
  - the same SFT base;
  - the same human-oracle demos;
  - whenever a method uses DR, the same visual-DR assets (`dr.py`, no Z1–Z3/G assets).

Framing:
- **Ours** applies a different mechanism to each gap type:
  - Z and ρ0: coverage (broad DR, frozen encoder).
  - T_c and T_p: identification, with a task-guided priority, an identifiability test, and a posterior.
  - R: tolerance from the success labels.
  - Dynamics: uncertainty penalty and KL regularization in RL.
- **Every baseline applies ONE mechanism to every gap**, unchanged across cells. The mechanisms are: coverage, identification, adaptation, pessimism, real data in the policy.

| Group | Mechanism for all gaps | Baseline | Real data | Training | Policies |
|---|---|---|---|---|---|
| A. Zero-shot | none (nominal sim) | A1: existing 11 rows | none | as in the gap table | done |
| | coverage (DR) | A2: DR(prior) + Offline distill. (Tobin 2017, Peng 2018) | none | train_bc on DR demos | 1 / task |
| | coverage (DR) | A4: DR(prior) + Residual | none | residual RL on A2's policy under `dr.PRIOR` + visual DR | 1 / task |
| | coverage + pessimism | A5: SPiDR-style (As et al., NeurIPS 2025) = ours without calibration | none | our stages 1+2, p(ξ) = prior, υ penalty | 1 / task |
| | adaptation | A6: RMA (Kumar et al., RSS 2021) | none | residual actor on z = μ(ξ), then adaptation module φ(history) → z, under `dr.PRIOR` + visual DR, on A2's policy | 1 / task |
| B. Identification of everything | one estimator for all axes | B1: point SysID (Chebotar 2019-style) | 10 β eps | joint CMA-ES MAP of ξ_all (below); one sim, no DR; our stage 2 | per cell |
| | one estimator for all axes | B2: BayesSim (Ramos 2019) | 10 β eps | likelihood-free posterior over ξ_all from summary statistics; DR from it; our stage 2 | per cell |
| | identification + active data | B3: ASID (Memmel et al., ICLR 2024) | 10 episodes of its own Fisher-information exploration policy | SysID of the physics parameters from those episodes; train in the identified sim | per T cell (+1 shared exploration policy / task) |
| C. Real data in the policy | real data | C1: sim + real co-training (Maddukuri 2025) | 10 β eps (images) | the Offline distill. policy co-trained 30k steps on sim demos + real episodes (25% per batch) | per cell |
| | real data + RL | C2: RL-Co (arXiv 2602.12628, 2026) | 10 β eps (images) | C1 as warm start → RL in the nominal sim + β·L_SFT on real data (FPO++ as the PPO-style RL for our flow policy) | per cell |
| D. References | — | D1: β itself | — | — | per cell |
| | — | D2: ours with the true ξ | — | perfect calibration | per cell (subset) |
| | — | D3: privileged oracle | — | — | — |

## ξ_all for B1/B2 (Z and ρ0 estimated like T)
| Axis | Parameters | Discrepancy (B1) / summary statistic (B2) |
|---|---|---|
| ρ0 | spawn scale | perceived initial object poses (NLL under the sim's spawn distribution / pose moments) |
| Z | dr.py visual parameters: object/table texture id and albedo jitter, ambient + directional light intensity and color, env-map on/off, cable radius | frozen SFT-encoder features of real vs sim images rendered at the same robot states (feature distance / feature mean+std) |
| T_c | delay, gain | multiple-shooting replay TCP error / TCP-error statistics |
| T_p | friction, mass, restitution, finger friction (all of them, equal weight, no priority, no identifiability test) | replay object end-pose error / end-pose statistics |
| R | tolerance k | success labels vs perceived end poses (B2: in the statistics; B1: likelihood term) |

- **B1/B2 keep our training** (shared stage 1, per-cell stage 2), so the only difference from ours is the calibration module.
- **In stage 2 they use their estimated distribution for every axis**, including the visual parameters and ρ0, instead of our broad coverage DR.

## Dropped / not included
- **C2 real-env RFT**: dropped (user, 2026-12-10).
- **A3 DR + DAgger**: optional, expensive.
- **SimOpt**: needs iterative real rollouts.
- **RialTo / digital twins**: needs reconstruction, which is excluded by design.
- **GAT/GARAT**: T only; could be added as an action-grounding representative.

## Ablations of ours (separate table)
- no priority
- no identifiability test
- no υ (`--lambda-u 0`)
- no KL (`--res-l2 0`)
- stage 1 only
- stage 2 only (from SFT)
- unfrozen encoder

## Compute
- One stage-2 run takes roughly 2.5–3 GPU-h. PickCube A reached iter 120 after ~1 h of wall-clock time on a shared GPU.
- Proposal: B1/B2/B3/D2 only on the larger magnitude of each axis (12 + visual/ρ/R cells per task subset), ablations on PickCube + StackCube.

## Implementation changes vs v2 (2026-12-10)
- **A4 and A6 start from A2's DR policy, not from the SFT policy.**
  - The SFT encoder never saw visual DR. The residual on the frozen SFT features scored 0.00 in the prior-DR sim, so the sparse reward never fires.
  - The comparison stays clean: A4 = A2 + residual RL, and A6 = A4 + adaptation.
- **Ablation "stage 2 only"** runs on the SFT base without visual DR (`--visual none`), for the same reason.
- **B1/B2's parametric visual space** (`dr.VIS_PARAMS`) contains the nominal A look exactly. Its nominal values render variant A.
- **B3 (ASID)** uses a parametric exploration primitive optimized by CEM for tr(I⁻¹), instead of an RL exploration policy. Its task policy is trained on the SFT base without visual DR, since ASID has no mechanism for Z.
- **C2 (RL-Co)** runs 100 FPO++ iterations per cell (the FPO++ row used 350 per task).
