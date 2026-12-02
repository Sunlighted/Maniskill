"""Motion-planning demos for the everyday-object tasks (daily_envs.py).

Usage: daily_mp.py -e PickCubeDaily-v1 -n 100 [--only-count-success] [--num-procs 8] [--record-dir demos_daily]
Takes the same flags as mani_skill/examples/motionplanning/panda/run.py; the stock solvers hard-code 4 cm cube
offsets, so each task gets a solver that uses the swapped objects' true extents instead.
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import sapien
from transforms3d.euler import euler2quat

sys.path.insert(0, str(Path(__file__).parent))
import daily_envs  # noqa: E402,F401  (registers <Task>Daily-v1)
from daily_envs import (HAMMER_HANDLE_Y, PLUM_IN_BOWL_Z)  # noqa: E402
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb  # noqa: E402
from mani_skill.examples.motionplanning.panda import run  # noqa: E402
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver  # noqa: E402


def _planner(env, **kw):
    return PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=env.unwrapped.agent.robot.pose,
                                        visualize_target_grasp_pose=False, print_env_info=False, **kw)


def _move(planner, pose):
    """Straight-line (screw) motion; fall back to RRTConnect when the screw path is infeasible."""
    res = planner.move_to_pose_with_screw(pose)
    if res == -1:
        res = planner.move_to_pose_with_RRTConnect(pose)
    return res


def _top_grasp(env, actor):
    """Top-down grasp at the OBB center, closing along the shortest horizontal OBB axis (fits the 8 cm gripper)."""
    obb = get_actor_obb(actor)
    T = np.asarray(obb.primitive.transform)
    ext = np.asarray(obb.primitive.extents)
    horiz = [i for i in range(3) if abs(T[2, i]) < 0.7]
    i = min(horiz, key=lambda k: ext[k])
    closing = T[:3, i].copy()
    closing[2] = 0
    closing /= np.linalg.norm(closing)
    tcp_y = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    if closing @ tcp_y < 0:
        closing = -closing  # stay close to the current wrist yaw
    return env.agent.build_grasp_pose(np.array([0, 0, -1.0]), closing, T[:3, 3])


def _ok(*results):
    return all(r != -1 for r in results)


def solve_pick(env, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner, u = _planner(env), env.unwrapped
    grasp = _top_grasp(u, u.cube)
    if not _ok(_move(planner, grasp * sapien.Pose([0, 0, -0.05])),
               _move(planner, grasp)):
        return -1
    planner.close_gripper()
    res = _move(planner, sapien.Pose(u.goal_site.pose.sp.p + (grasp.p - u.cube.pose.sp.p), grasp.q))
    planner.close()
    return res


def _slide(env, side, goal_x):
    """Closed gripper behind (side=-1) or in front of (side=+1) the box along x, then slide to goal_x."""
    planner, u = _planner(env), env.unwrapped
    planner.close_gripper()
    hx = float(u._daily_half["cube"][0])
    p = u.obj.pose.sp.p
    q = u.agent.tcp.pose.sp.q
    z = max(float(p[2]), 0.015)
    start = np.array([p[0] + side * (hx + 0.02), p[1], z])
    if not _ok(_move(planner, sapien.Pose(start + [0, 0, 0.08], q)),
               _move(planner, sapien.Pose(start, q))):
        return -1
    res = _move(planner, sapien.Pose([goal_x + side * (hx + 0.01), p[1], z], q))
    planner.close()
    return res


def solve_push(env, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    return _slide(env, -1, float(env.unwrapped.goal_region.pose.sp.p[0]))


def solve_pull(env, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    return _slide(env, +1, float(env.unwrapped.goal_region.pose.sp.p[0]))


def _carry_and_release(planner, u, obj, grasp, target_center):
    """Lift the grasped object, move it so its center is at target_center, open."""
    lift = sapien.Pose([0, 0, 0.1]) * grasp
    if not _ok(_move(planner, lift)):
        return -1
    offset = target_center - obj.pose.sp.p
    if not _ok(_move(planner, sapien.Pose(lift.p + offset + [0, 0, 0.05], lift.q)),
               _move(planner, sapien.Pose(lift.p + offset, lift.q))):
        return -1
    planner.open_gripper()
    return planner.open_gripper(t=15)  # let the object settle so the static check passes


def solve_stack(env, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner, u = _planner(env), env.unwrapped
    grasp = _top_grasp(u, u.cubeA)
    if not _ok(_move(planner, grasp * sapien.Pose([0, 0, -0.05])),
               _move(planner, grasp)):
        return -1
    planner.close_gripper()
    dz = float(u._daily_half["cubeA"][2] + u._daily_half["cubeB"][2]) + 0.005
    res = _carry_and_release(planner, u, u.cubeA, grasp, u.cubeB.pose.sp.p + [0, 0, dz])
    planner.close()
    return res


def solve_place(env, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner, u = _planner(env), env.unwrapped
    grasp = _top_grasp(u, u.obj)
    if not _ok(_move(planner, grasp * sapien.Pose([0, 0, -0.05])),
               _move(planner, grasp)):
        return -1
    planner.close_gripper()
    # release just above the bowl, it settles onto the inner bottom
    res = _carry_and_release(planner, u, u.obj, grasp, u.bin.pose.sp.p + [0, 0, PLUM_IN_BOWL_Z + 0.03])
    planner.close()
    return res


def solve_lift_peg(env, seed=None, debug=False, vis=False):
    """Grasp the marker near one end, rotate it vertical about the closing axis, stand it on the table, release."""
    env.reset(seed=seed)
    planner, u = _planner(env, joint_vel_limits=0.75, joint_acc_limits=0.75), env.unwrapped
    h = float(u._daily_half["peg"][0])
    d = 0.6 * h
    peg = u.peg.pose.sp
    grasp = _top_grasp(u, u.peg)
    grasp = sapien.Pose((peg * sapien.Pose([d, 0, 0])).p, grasp.q)
    if not _ok(_move(planner, grasp * sapien.Pose([0, 0, -0.05])),
               _move(planner, grasp)):
        return -1
    planner.close_gripper()
    rel = grasp.inv() * peg  # marker pose in the TCP frame while held
    lift = sapien.Pose([0, 0, d + h + 0.04]) * grasp  # just enough for the marker to swing down clear of the table
    if not _ok(_move(planner, lift)):
        return -1
    for ang in (np.pi / 2, -np.pi / 2):
        final = lift * sapien.Pose(q=euler2quat(0, ang, 0))  # rotate about the TCP closing axis (y)
        if (final * rel).p[2] < final.p[2] - 0.5 * d:  # marker center hangs below the fingers
            break
    if not _ok(_move(planner, final)):
        return -1
    # hold so a lagging EE-delta controller (when converting this demo) catches up before the marker is set down;
    # the upright threshold is only 0.08 rad
    planner.close_gripper(t=10)
    held = final * rel
    bottom = held.p[2] - h
    res = _move(planner, sapien.Pose(final.p - [0, 0, bottom - 0.002], final.q))
    if res == -1:
        return res
    planner.close_gripper(t=10)
    res = planner.open_gripper()
    planner.close()
    return res


ROLL_SPEED, ROLL_STRIKE = 3.5, 0.25  # joint vel limit (rad/s) and strike length (m), best of a sweep on seeds 0-7


def solve_roll(env, seed=None, debug=False, vis=False):
    """Closed gripper behind the ball (away from the goal), then a fast strike through it towards the goal."""
    env.reset(seed=seed)
    planner, u = _planner(env, joint_vel_limits=ROLL_SPEED, joint_acc_limits=2 * ROLL_SPEED), env.unwrapped
    planner.close_gripper()
    p, g = u.ball.pose.sp.p, u.goal_region.pose.sp.p
    r = float(u.ball_radius)
    d = g[:2] - p[:2]
    d = np.array([*(d / np.linalg.norm(d)), 0])
    q = u.agent.tcp.pose.sp.q
    start = p - d * (r + 0.04)
    start[2] = r
    if not _ok(_move(planner, sapien.Pose(start + [0, 0, 0.08], q)),
               _move(planner, sapien.Pose(start, q))):
        return -1
    res = planner.move_to_pose_with_screw(sapien.Pose(start + d * ROLL_STRIKE, q))
    if res == -1:
        return res
    res = planner.close_gripper(t=40)  # hold still while the ball rolls out
    planner.close()
    return res


def solve_pull_tool(env, seed=None, debug=False, vis=False):
    """Grasp the hammer handle, place the head just behind the box (handle alongside it), pull towards the robot."""
    env.reset(seed=seed)
    planner, u = _planner(env, joint_vel_limits=0.75, joint_acc_limits=0.75), env.unwrapped
    tool = u.l_shape_tool.pose.sp
    tool_y = tool.to_transformation_matrix()[:3, 1]
    tcp_y = u.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    closing = tool_y if tool_y @ tcp_y > 0 else -tool_y
    grasp = u.agent.build_grasp_pose(np.array([0, 0, -1.0]), closing, (tool * sapien.Pose([0.04, HAMMER_HANDLE_Y, 0])).p)
    if not _ok(_move(planner, grasp * sapien.Pose([0, 0, -0.05])),
               _move(planner, grasp)):
        return -1
    planner.close_gripper()
    rel = tool.inv() * grasp  # TCP in the tool frame
    lift = sapien.Pose([0, 0, 0.15]) * grasp
    if not _ok(_move(planner, lift)):
        return -1
    cube = u.cube.pose.sp.p
    target_tool = sapien.Pose(cube + u.hook_offset().cpu().numpy(), tool.q)
    target_tool.set_p([*target_tool.p[:2], tool.p[2]])
    hook = target_tool * rel
    if not _ok(_move(planner, sapien.Pose(hook.p + [0, 0, 0.1], hook.q)),
               _move(planner, hook)):
        return -1
    # pull until the box is well inside the 0.6 m success radius around the robot base
    pull = float(cube[0] - u.agent.robot.pose.sp.p[0]) - 0.45
    res = _move(planner, sapien.Pose(hook.p - [max(pull, 0.2), 0, 0], hook.q))
    planner.close()
    return res


SOLVERS = {
    "PickCubeDaily-v1": solve_pick,
    "PushCubeDaily-v1": solve_push,
    "PullCubeDaily-v1": solve_pull,
    "StackCubeDaily-v1": solve_stack,
    "PlaceSphereDaily-v1": solve_place,
    "LiftPegUprightDaily-v1": solve_lift_peg,
    "LiftPenUprightDaily-v1": solve_lift_peg,
    "LiftCanUprightDaily-v1": solve_lift_peg,
    "RollBallDaily-v1": solve_roll,
    "PullCubeToolDaily-v1": solve_pull_tool,
}

if __name__ == "__main__":
    run.MP_SOLUTIONS.update(SOLVERS)
    mp.set_start_method("fork")  # children must inherit the Daily registrations and solvers
    run.main(run.parse_args())
