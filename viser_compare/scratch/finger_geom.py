import gymnasium as gym, numpy as np, mani_skill.envs, trimesh
env = gym.make("SlidePuck-v1", obs_mode="state", sim_backend="physx_cpu"); env.reset(seed=0); u = env.unwrapped
tcp = u.agent.tcp.pose.sp
for l in (u.agent.finger1_link, u.agent.finger2_link):
    for s_ in l._objs[0].get_collision_shapes():
        v = s_.get_vertices() if hasattr(s_, "get_vertices") else None
        if v is None: continue
        sc = s_.get_scale() if hasattr(s_, "get_scale") else np.ones(3)
        w = (l.pose.sp * s_.get_local_pose()).to_transformation_matrix()
        pts = (w[:3, :3] @ (v * sc).T).T + w[:3, 3]
        rel = (tcp.inv().to_transformation_matrix() @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        print(l.name, "extent in TCP frame (x,y,z) min", rel.min(0).round(4), "max", rel.max(0).round(4))
