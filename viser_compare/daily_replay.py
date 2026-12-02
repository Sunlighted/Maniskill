"""mani_skill.trajectory.replay_trajectory with the <Task>Daily-v1 envs registered (forked workers inherit them).

Example: daily_replay.py --traj-path demos_daily/StackCubeDaily-v1/motionplanning/trajectory.h5 \
    -c pd_ee_delta_pose -o state --save-traj --num-envs 8 -b cpu
"""
import multiprocessing as mp
import sys
from pathlib import Path

import sapien

sys.path.insert(0, str(Path(__file__).parent))
import daily_envs  # noqa: E402,F401
from mani_skill.trajectory import replay_trajectory  # noqa: E402
from mani_skill.trajectory.utils.actions import conversion  # noqa: E402

_delta_pose_to_pd_ee_delta = conversion.delta_pose_to_pd_ee_delta


def _delta_in_root_frame(controller, delta_pose, pos_only=False):
    """from_pd_joint_pos_to_ee computes the EE delta in the world frame, but the controller reads it in the robot
    root frame. Identical for an unrotated base; RollBall's base is yawed -90 deg, which swaps x/y and makes every
    converted step diverge. Rotate the delta into the root frame first."""
    r = sapien.Pose(q=controller.articulation.pose.sp.q)
    delta = sapien.Pose((r.inv() * sapien.Pose(delta_pose.p)).p, (r.inv() * sapien.Pose(q=delta_pose.q) * r).q)
    return _delta_pose_to_pd_ee_delta(controller, delta, pos_only)


conversion.delta_pose_to_pd_ee_delta = _delta_in_root_frame

if __name__ == "__main__":
    mp.set_start_method("fork")
    replay_trajectory.main(replay_trajectory.parse_args())
