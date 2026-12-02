"""Ray-traced cameras (variant G's VISER rt_soft_ao shader) with GPU-parallel PhysX.

SAPIEN only builds batched CUDA camera groups for the rasterizer ("only rasterization renderer supports camera cuda
buffer"), so ManiSkill cannot create G's sensors under physx_cuda. Physics stays batched on the GPU; before rendering,
all body poses are copied back to the per-env CPU render scenes (RenderSystemGroup only updates the GPU-side copies
used by batched rasterization, so ray-traced cameras saw stale link/camera poses), and the camera group is replaced
by one that takes each sub-scene's picture in turn and stacks them, which is what ManiSkill's camera code reads.
Call enable() before building the env.
"""
import torch

from mani_skill.envs import scene as ms_scene
from mani_skill.sensors.camera import Camera


class _Stacked:
    def __init__(self, t):
        self._t = t

    def torch(self):
        return self._t


class SerialCameraGroup:
    def __init__(self, cams):
        self.cams = cams

    def take_picture(self):
        for c in self.cams:
            c.take_picture()

    def get_picture_cuda(self, name):
        return _Stacked(torch.stack([c.get_picture_cuda(name).torch() for c in self.cams]))


def _setup_sensors(self, sensors):
    for name, sensor in sensors.items():
        if isinstance(sensor, Camera):
            sensor.camera.camera_group = self.camera_groups[name] = SerialCameraGroup(sensor.camera._render_cameras)
        else:
            raise NotImplementedError(f"sensor type {type(sensor)} is not supported")


def _update_render(self, update_sensors=True, update_human_render_cameras=True):
    if not self.gpu_sim_enabled:
        return _orig_update_render(self, update_sensors, update_human_render_cameras)
    if not self._sensors_initialized and update_sensors:
        _setup_sensors(self, self.sensors)
        self._sensors_initialized = True
    if not self._human_render_cameras_initialized and update_human_render_cameras:
        _setup_sensors(self, self.human_render_cameras)
        self._human_render_cameras_initialized = True
    self.px.sync_poses_gpu_to_cpu()
    for sub in self.sub_scenes:
        sub.update_render()


_orig_update_render = ms_scene.ManiSkillScene._sapien_update_render


def enable():
    ms_scene.ManiSkillScene._sapien_update_render = _update_render
