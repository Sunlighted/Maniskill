"""Preliminary transfer-gap table (paper Table II) from rl_runs/fp/unified_eval.csv (gap_runner.py's 50-episode evals).

Rows: methods. Columns, three header rows: task / gap axis (Table I) / magnitude; each task block starts with Sim (A
on the same 50 episodes). --metric sr: success rates (%); gap: transfer gap Sim - SR (pp). --avg: one block, the mean
over the tasks (main text); without it one block per task (appendix). Pending cells: $\\cdot$.
Usage: python make_gap_table.py [--metric sr|gap] [--avg] [--format latex|md] [--out file]
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).parent
METHODS = [("SFT", "_bc_"), ("Offline distill.", "_distill_n1000_"),
           ("Offline distill. (no retry)", "_distillclean_n1000_"), ("Offline distill. (planner)", "_distillmp_n1000_"),
           ("DAgger", "_dagger_r12_"),
           ("FPO++", "_fpo_l05n06_"), ("QF3", "_qf3_lb003_"), ("Residual", "_residual_rs02en15_"),
           ("IQL steering", "@iqls"), ("RFT + steering", "@rfts"), ("Steering w/ QF3 critic$^\\dagger$", "@qgs"),
           ("Ours", "_ours_residual_")]
GROUPS = [0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 4]  # 4: ours (calibrated on 10 real episodes per cell)  # \midrule between categories: base / distillation / direct RL / frozen + module
# baselines under our setting (BASELINES.md): one mechanism for every gap; group letters as there.
# ddagger: B4 calibrates from the full real state (DROPO's assumption, privileged for calibration only)
BASELINES = [("DR + offline distill. (A2)", "_distilldr_n1000_", "A"), ("DR + residual (A4)", "_dr_residual_", "A"),
             ("SPiDR-style (A5)", "_spidr_residual_", "A"), ("RMA (A6)", "_rma_", "A"),
             ("Object-centric residual (A7)", "_ocres_residual_", "A"),
             ("Point SysID (B1)", "_sysid_residual_", "B"), ("BayesSim (B2)", "_bayessim_residual_", "B"),
             ("ASID (B3)", "_asid_residual_", "B"), ("E-DROPO$^\\ddagger$ (B4)", "_dropo_residual_", "B"),
             ("Sim+real co-training (C1)", "_cotrain_", "C"), ("RL-Co (C2)", "_rlco_", "C"),
             ("VLaRL (C3)", "_vlarl_residual_", "C"), ("Ours", "_ours_residual_", "O"),
             ("Ours, true $\\xi$ (D2)", "_true_residual_", "D"), ("$\\beta$ (D1)", "@ref:beta", "D"),
             ("Privileged oracle (D3)", "@ref:oracle", "D")]
ABLATIONS = [("Ours", "_ours_residual_", "O"), ("w/o priority", "_ours_noprio_residual_", "X"),
             ("w/o identifiability test", "_ours_noident_residual_", "X"),
             ("w/o $\\upsilon$ penalty", "_ours_nou_residual_", "X"), ("w/o KL", "_ours_nokl_residual_", "X"),
             ("stage 1 only", "_distillours_n1000_", "X"), ("stage 2 only (SFT base)", "_ours_s2only_residual_", "X")]
# (axis label, [(setting, magnitude label)])
AX = {"Z": ("$Z$", [("Z1", "tex."), ("Z2", "+table"), ("Z3", "+light"), ("G", "+RT")]),
      "rho": ("$\\rho_0$", [("rho:1.5", "$\\times$1.5"), ("rho:2", "$\\times$2")]),
      "Tp": ("$T_\\text{p}$", [("friction:0.5", "$\\mu{\\times}0.5$"), ("friction:0.25", "$\\mu{\\times}0.25$"),
                               ("mass:2", "$m{\\times}2$"), ("mass:5", "$m{\\times}5$")]),
      "Tc": ("$T_\\text{c}$", [("delay:2", "100\\,ms"), ("delay:4", "200\\,ms"), ("gain:0.7", "$K{\\times}0.7$"),
                               ("gain:1.5", "$K{\\times}1.5$")]),
      "R": ("$R$", [("tol:1.5", "$\\times$1.5"), ("tol:2.5", "$\\times$2.5")])}
AXES = ["Z", "rho", "Tp", "Tc", "R"]
TASKS = ["PickCube", "StackCube", "PullCubeTool"]


def method_of(name, methods=None):
    if methods is not None:
        return next((m for m, key, *_ in methods if key in name), None)
    if "@rfts" in name:  # RFT policy steered by its own visual critic
        return "RFT + steering"
    if "@qgs" in name:  # frozen SFT steered by a QF3 run's critic, not the QF3 policy
        return "Steering w/ QF3 critic$^\\dagger$"
    if "@iqls" in name:  # frozen SFT steered by a visual IQL critic
        return "IQL steering"
    return next((m for m, key in METHODS if key in name), None)


def load(episodes=50, methods=None):
    res = {}
    for row in csv.reader(open(ROOT / "rl_runs/fp/unified_eval.csv")):
        if len(row) < 9 or int(row[4]) != episodes:
            continue
        m = method_of(row[2], methods)
        if m:
            res[row[1], m, row[8] or row[7]] = float(row[5])  # setting: the gap, else the variant; latest wins
    ref = ROOT / "rl_runs/ours/ref.csv"  # D1 / D3 (collect_real.py --eval): task, beta|oracle, cell, n, sr, se
    if methods is not None and ref.exists():
        for t, who, c, n, sr, _ in csv.reader(open(ref)):
            m = method_of(f"@ref:{who}", methods)
            if m:
                res[t, m, c] = float(sr)
        for (t, m, c), v in list(res.items()):  # beta / the oracle do not see images: Z cells = A
            if c == "A" and m in {mm for mm, key, *_ in methods if key.startswith("@ref")}:
                for z, _ in AX["Z"][1]:
                    res.setdefault((t, m, z), v)
    return res


def cell(res, tasks, m, setting, metric, pending="$\\cdot$"):
    """Mean over `tasks` (pending unless every task has the result, and its Sim baseline for the gap metric)."""
    vals = []
    for t in tasks:
        sim, v = res.get((t, m, "A")), res.get((t, m, setting))
        if v is None or (metric == "gap" and setting != "A" and sim is None):
            return pending
        vals.append(v if setting == "A" or metric == "sr" else sim - v)
    return str(round(100 * sum(vals) / len(vals)))  # round(): no "-0"


def blocks(avg):
    return [("Mean over " + ", ".join(TASKS), TASKS)] if avg else [(t, [t]) for t in TASKS]


def latex(res, metric, avg, rows=None):
    out = []
    settings = [s for ax in AXES for s, _ in AX[ax][1]]
    n = 1 + len(settings)
    for title, tasks in blocks(avg):
        out.append(f"\\begin{{tabular}}{{@{{}}l c {' '.join('c' * len(AX[ax][1]) for ax in AXES)}@{{}}}}")
        out.append("\\toprule")
        out.append(f" & \\multicolumn{{{n}}}{{c}}{{{title}}} \\\\")
        out.append(f"\\cmidrule(l){{2-{n + 1}}}")
        row, rules, c = [" & Sim"], [], 3
        for ax in AXES:
            k = len(AX[ax][1])
            row.append(f"\\multicolumn{{{k}}}{{c}}{{{AX[ax][0]}}}")
            rules.append(f"\\cmidrule(lr){{{c}-{c + k - 1}}}")
            c += k
        out.append(" & ".join(row) + " \\\\")
        out.append("".join(rules))
        out.append("Method & -- & " + " & ".join(lab for ax in AXES for _, lab in AX[ax][1]) + " \\\\")
        out.append("\\midrule")
        rows_ = rows or [(m, k, g) for (m, k), g in zip(METHODS, GROUPS)]
        for i, (m, _, g) in enumerate(rows_):
            if i and g != rows_[i - 1][2]:
                out.append("\\midrule")
            out.append(" & ".join([m] + [cell(res, tasks, m, s, metric) for s in ["A"] + settings]) + " \\\\")
        out.append("\\bottomrule")
        out.append("\\end{tabular}")
        out.append("\\\\[4pt]")
    what = ("success rates (\\%)" if metric == "sr" else
            "transfer gaps $G_X^k(\\delta)$ (Eq.~\\ref{eq:transfer-gap}, percentage points; higher is more sensitive)")
    where = (f"averaged over {', '.join(TASKS)}" if avg else "per task")
    return "\n".join([
        "\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}", *out[:-1],
        f"\\caption{{Preliminary {what}, {where}, of a small flow policy post-trained in $\\mathcal{{M}}_\\text{{sim}}$ "
        "by each method, with one POMDP component perturbed at a time (Table~\\ref{tab:tasks}). Sim: nominal simulator. "
        "$Z$: cumulative appearance changes towards the visually realistic counterpart (tex.: scanned object textures; "
        "+table: real tabletop; +light: HDR environment light; +RT: ray-traced rendering). $\\rho_0$: object spawn "
        "offsets scaled. $T_\\text{p}$: object friction $\\mu$ or mass $m$ scaled. $T_\\text{c}$: action latency "
        "(at 20\\,Hz control) or controller gain $K$ scaled. $R$: success criterion tightened by the factor (PickCube "
        "goal radius and StackCube alignment tolerance divided by it, PullCubeTool required pull distance multiplied by "
        "it). 50 episodes per task and cell, the same initial states in every column"
        + (" (s.e.\\ $\\le$ 7 per task)" if not avg else "") + ". "
        "Offline distill.: the SFT policy fine-tuned on 1000 episodes of the privileged scripted expert that also "
        "provides DAgger's corrections; (no retry): only its episodes without a re-planned (retried) subtask, i.e. "
        "without recovery behavior; (planner): 1000 open-loop motion-planner demos instead. "
        "IQL steering: the frozen SFT policy steered at test time by the Q-gradient of a visual critic trained with IQL "
        "on oracle-corrected and SFT rollouts (V-GPS-style). RFT + steering: the policy fine-tuned on the successes of "
        "its own steered rollouts and deployed with the steering of a visual critic that evaluates the steered policy. "
        "$^\\dagger$The frozen SFT policy steered by the "
        "privileged critic of the QF3 run (an upper bound, not deployable).}",
        "\\label{tab:prelim" + ("" if avg else "-tasks") + "}", "\\end{table*}"])


def markdown(res, metric, avg, rows=None):
    lines = []
    settings = ["A"] + [s for ax in AXES for s, _ in AX[ax][1]]
    labs = ["–"] + [lab for ax in AXES for _, lab in AX[ax][1]]
    heads = ["Sim"] + [AX[ax][0] if i == 0 else "" for ax in AXES for i in range(len(AX[ax][1]))]
    for title, tasks in blocks(avg):
        lines.append(f"**{title}**\n")
        lines.append("| Method | " + " | ".join(heads) + " |")
        lines.append("|---|" + "---|" * len(heads))
        lines.append("| | " + " | ".join(labs) + " |")
        for m, *_ in rows or METHODS:
            lines.append(f"| {m} | " + " | ".join(cell(res, tasks, m, s, metric, "·") for s in settings) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="sr", choices=["sr", "gap"])
    ap.add_argument("--format", default="latex", choices=["latex", "md"])
    ap.add_argument("--avg", action="store_true", help="one block: the mean over the tasks")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", default="prelim", choices=["prelim", "baselines", "ablations"],
                    help="prelim: the transfer-gap study's methods; baselines / ablations: BASELINES.md")
    a = ap.parse_args()
    rows = {"prelim": None, "baselines": BASELINES, "ablations": ABLATIONS}[a.rows]
    res = load(methods=rows)
    text = (latex if a.format == "latex" else markdown)(res, a.metric, a.avg, rows)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
