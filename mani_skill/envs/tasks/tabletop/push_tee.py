import numpy as np
import torch

from mani_skill.agents.robots.panda import PandaWristCam
from mani_skill.envs.tasks.tabletop.push_t import PushTEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder


@register_env("PushTee-v1", max_episode_steps=900)
class PushTeeEnv(PushTEnv):
    """
    PushT-v1 (Diffusion Policy's push-T: push a T-shaped block into a fixed target pose, success at >= 90% overlap)
    with the Panda gripper + wrist camera used by the other tasks instead of the stick robot: the closed fingers are
    the pusher. Friction-dominated, non-prehensile: how the T moves under a push depends on the T-table friction and
    its mass distribution. Same T (0.8 kg, friction 3), goal and randomization as PushT-v1; a longer horizon since a
    human-like demonstrator pushes, looks, and pushes again.
    """

    SUPPORTED_ROBOTS = ["panda_wristcam"]
    TABLE_SCENE_BUILDER = TableSceneBuilder  # wood table like every other task (PushT-v1: plain white)
    agent: PandaWristCam

    # T outline in its own frame (center of mass at the origin): crossbar and stem rectangles (center, half size)
    BAR = ((0.0, -0.0375), (0.1, 0.025))
    STEM = ((0.0, 0.0625), (0.025, 0.075))
    HALF_THICK = 0.02

    def __init__(self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, **kwargs):
        super().__init__(*args, robot_uids=robot_uids, robot_init_qpos_noise=robot_init_qpos_noise, **kwargs)

    def evaluate(self):
        info = super().evaluate()
        info["overlap"] = self.pseudo_render_intersection()
        return info
