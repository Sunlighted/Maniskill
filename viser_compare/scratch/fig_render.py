"""Render one characteristic frame per task (state from fig_states.py) in one appearance variant (one RT variant per
process). Usage: fig_render.py VARIANT STATE_DIR OUT_DIR [tasks...]  -> OUT_DIR/<task>_<variant>.png"""
import sys, pickle, numpy as np, torch, sapien
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from PIL import Image
import mani_skill.envs  # noqa
from mani_skill.utils import sapien_utils, common
from realism import make_env, shader_config

H = 640


def pick(task, r):
    """(step index, camera eye, camera target, fov) for one successful oracle episode."""
    m, f = r["mets"], r["first"]
    if task == "InsertKey-v1":  # key in the lock, turning
        t = max(f - 3, 0); c = m[t]["key"]
        return t, c + [0.33, -0.05, 0.23], c + [-0.01, 0, -0.02], 0.55  # side view: lock not hidden by the hand
    if task == "BalanceBar-v1":  # bar resting on the post, hand just let go
        t = f; c = m[t]["bar"]
        return t, c + [0.30, -0.34, 0.12], c + [0, 0, -0.03], 0.6
    if task == "SlidePuck-v1":  # puck half way between the strike and the target
        x0, x1 = m[0]["puck"][0], m[f]["puck"][0]
        t = int(np.argmin([abs(mm["puck"][0] - (x0 + x1) / 2) for mm in m[:f + 1]]))
        c = (m[t]["puck"] + m[f]["puck"]) / 2
        return t, c + [-0.30, -0.50, 0.38], c + [0.02, 0, 0], 0.7
    if task == "PlaceFragile-v1":  # glass held ~1.5 cm above the coaster, about to be set down
        z = np.array([mm["glass"][2] for mm in m[:f + 1]]) - 0.045 - 0.004
        ok = np.where((z > 0.008) & (z < 0.025) & (np.arange(len(z)) > f // 3))[0]
        t = int(ok[-1]) if len(ok) else max(f - 20, 0); c = m[t]["glass"]
        return t, c + [0.26, -0.30, 0.10], c + [0, 0, -0.01], 0.6
    if task == "WipeTable-v1":  # sponge coming down onto the (still whole) stain
        cf = np.array([mm.get("clean_frac", 0) for mm in m[:f + 1]])
        t = max(int(np.argmax(cf > 0)) - 6, 0); c = m[t]["sponge"]
        return t, c + [0.26, -0.28, 0.20], c + [0.03, 0.02, -0.015], 0.55
    if task == "AssembleNut-v1":  # nut centred over the peg, about to be lowered
        t = int(0.9 * f); c = m[t]["nut"]
        return t, c + [0.30, -0.30, 0.22], c + [0, 0, -0.06], 0.7
    if task == "PushTee-v1":  # tee most of the way to its goal pose
        t = int(0.7 * f); c = m[t]["tee"]
        return t, c + [0.25, 0.30, 0.30], c, 0.75
    if task == "PickCube-v1":  # object lifted to the goal
        t = max(f - 5, 0); c = m[t]["cube"]
        return t, c + [0.30, -0.30, 0.22], c + [0, 0, -0.05], 0.7
    if task == "StackCube-v1":  # cube A just above cube B
        t = max(f - 5, 0); c = m[t]["cubeB"]
        return t, c + [0.25, 0.30, 0.25], c + [0, 0, 0.02], 0.7
    if task == "PullCubeTool-v1":  # hammer hooked behind the can, pulling it in
        t = int(0.6 * f); c = m[t]["cube"]
        return t, c + [0.40, 0.0, 0.30], c + [-0.06, 0, 0], 0.75
    raise KeyError(task)


def to_dev(d, dev):
    return {k: (to_dev(v, dev) if isinstance(v, dict) else torch.as_tensor(v, device=dev)) for k, v in d.items()}


variant, sdir, odir = sys.argv[1:4]
tasks = sys.argv[4:] or ["InsertKey-v1", "BalanceBar-v1", "SlidePuck-v1", "PlaceFragile-v1", "WipeTable-v1",
                         "AssembleNut-v1", "PushTee-v1", "PickCube-v1", "StackCube-v1", "PullCubeTool-v1"]
sc = shader_config(variant)
for task in tasks:
    res = pickle.load(open(f"{sdir}/{task}.pkl", "rb"))
    r = next(v for v in res.values() if v["first"] >= 0)
    t, eye, tgt, fov = pick(task, r)
    kw = dict(board_friction=1 / 3) if task == "SlidePuck-v1" else {}
    env = make_env(task, variant, daily=True, num_envs=1, obs_mode="state", sim_backend="physx_cpu",
                   render_mode="rgb_array", human_render_camera_configs=dict(
                       pose=sapien_utils.look_at(list(eye), list(tgt)), width=H, height=H, fov=fov, **sc), **kw)
    env.reset(seed=0)
    env.set_state_dict(to_dev(r["states"][t], env.device))
    if variant != "A":
        env._update_cables()  # cables follow the links only on reset / step / get_obs, not on set_state_dict
        for name, act in env.scene.actors.items():  # figure only: no visual distractors
            if name.startswith("distractor_"):
                act.set_pose(sapien.Pose([0, 0, -10]))
        env.scene.update_render()
    img = env.render()[0].cpu().numpy().astype(np.uint8)
    Image.fromarray(img).save(f"{odir}/{task}_{variant}.png")
    print(task, variant, "step", t, "of", len(r["states"]), flush=True)
    env.close()
