"""Physics probe for BalanceBar: tilt when lifted at the bar center vs COM offset; balance when placed by COM."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import gymnasium as gym, numpy as np, sapien, torch
import mani_skill.envs
from precision_expert import Expert, topdown, OPEN, CLOSE
mode = sys.argv[1]
SM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
for slug in [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]:
    env = gym.make("BalanceBar-v1", obs_mode="state", control_mode="pd_ee_pose", sim_backend="physx_cpu",
                   max_episode_steps=10000, com_offset=slug, slug_mass=SM)
    env.reset(seed=0); u = env.unwrapped; ex = Expert(env)
    bar = u.bar.pose.sp; R = bar.to_transformation_matrix()[:3, :3]
    com = float(u.com_x.item())
    gx = 0.0 if mode in ("tilt", "naive") else com
    g = topdown(R[:, 1], (bar * sapien.Pose([gx, 0, 0.004])).p)
    ex.goto(sapien.Pose([0, 0, 0.08]) * g); ex.goto(g, tol_p=0.003); ex.gripper(CLOSE)
    ex.goto(sapien.Pose([0, 0, 0.06]) * g)
    for _ in range(20): ex._act(ex.tcp())
    x = u.bar.pose.sp.to_transformation_matrix()[:3, 0]
    tilt = np.degrees(np.arcsin(abs(x[2])))
    if mode == "tilt":
        print(f"slug {slug:.2f} com {com*100:.1f}cm: tilt after lift {tilt:.1f} deg grasped {bool(u.agent.is_grasping(u.bar).item())}")
    else:
        top = u.post_top[0].cpu().numpy()
        ref = (lambda: u.bar.pose.sp) if mode == 'naive' else (lambda: u.com_pose.sp)
        tcp_in_com = ref().inv() * ex.tcp()
        tgt = sapien.Pose(top + [0, 0, u.BAR_HALF[2] + 0.002], u.bar.pose.sp.q)
        # keep the bar's current orientation; put its COM over the post
        ex.goto(sapien.Pose([0, 0, 0.08]) * (sapien.Pose(top + [0, 0, u.BAR_HALF[2]]) * sapien.Pose(q=ref().q) * tcp_in_com))
        tcp_in_com = ref().inv() * ex.tcp()
        ex.goto(sapien.Pose(top + [0, 0, u.BAR_HALF[2] + 0.003]) * sapien.Pose(q=ref().q) * tcp_in_com, tol_p=0.002)
        ex.gripper(OPEN); ex.goto(sapien.Pose([0, 0, 0.08]) * ex.tcp())
        for _ in range(20): ex._act(ex.tcp())
        ev = u.evaluate()
        print(f"slug {slug:.2f} com {com*100:.1f}cm: tilt-in-hand {tilt:.1f} success {bool(ev['success'].item())} hold {int(ev['hold_steps'].item())} com_err {float(ev['com_err'].item())*100:.1f}cm on_post {bool(ev['on_post'].item())}")
    env.close()
