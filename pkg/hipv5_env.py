"""
Minimal Gymnasium environment for the HipV5 biped (hipv5.xml), ready for Stable-Baselines3.

    from hipv5_env import HipV5Env
    env = HipV5Env()                       # or HipV5Env(task="stand")
    obs, _ = env.reset(seed=0)
    obs, r, term, trunc, info = env.step(env.action_space.sample())

Action  (6,)  target joint angle offsets in [-1, 1], scaled by ACTION_SCALE rad around the stand pose
Obs     (33,) torso up-vector (3), gyro (3), joint pos rel. stand (6), joint vel (6), previous action (6),
              torso lin vel in body frame (3), sole contact flags (2), stand-pose targets (6, constant)
Physics 500 Hz, control 50 Hz (frame_skip 10).
"""
import numpy as np, mujoco, os
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:                      # fall back to a duck-typed stub so the file imports without gymnasium
    gym = None

ACTION_SCALE = np.radians(35.0)
FRAME_SKIP = 10

class HipV5Env(gym.Env if gym else object):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, xml=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hipv5.xml"),
                 task="stand", target_vx=0.0, render_mode=None, max_steps=1000):
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.task, self.target_vx, self.render_mode, self.max_steps = task, target_vx, render_mode, max_steps
        self.key = self.model.key("stand").id
        self.q_stand = self.model.key_qpos[self.key][7:].copy()
        self.ctrl_stand = self.model.key_ctrl[self.key].copy()
        self.gear = self.model.actuator_gear[:, 0].copy()
        self.jlo, self.jhi = self.model.jnt_range[1:, 0], self.model.jnt_range[1:, 1]
        self.sid = {s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, s) for s in
                    ("imu_gyro", "torso_up", "torso_vel", "touch_L", "touch_R")}
        self.renderer = None
        n_obs = 3 + 3 + 6 + 6 + 6 + 3 + 2 + 6
        if gym:
            self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float64)
            self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        self.prev_action = np.zeros(6); self.steps = 0

    def _sensor(self, name):
        i = self.sid[name]; a = self.model.sensor_adr[i]
        return self.data.sensordata[a:a + self.model.sensor_dim[i]]

    def _obs(self):
        d = self.data
        up = self._sensor("torso_up")
        R = d.xmat[1].reshape(3, 3)
        v_body = R.T @ self._sensor("torso_vel")
        contacts = np.array([self._sensor("touch_L")[0] > 0.5, self._sensor("touch_R")[0] > 0.5], float)
        return np.concatenate([up, self._sensor("imu_gyro"), d.qpos[7:] - self.q_stand, d.qvel[6:],
                               self.prev_action, v_body, contacts, self.q_stand])

    def reset(self, seed=None, options=None):
        if gym: super().reset(seed=seed)
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)
        self.data.qpos[7:] += rng.uniform(-0.05, 0.05, 6)            # small joint noise
        self.data.qvel[:] = rng.uniform(-0.05, 0.05, self.model.nv)
        self.data.ctrl[:] = self.ctrl_stand
        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(6); self.steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        q_target = np.clip(self.q_stand + ACTION_SCALE * action, self.jlo, self.jhi)
        self.data.ctrl[:] = q_target * self.gear                     # knee ctrl is the servo-horn angle
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        up = self._sensor("torso_up"); z = self.data.qpos[2]
        v = self._sensor("torso_vel")
        fell = up[2] < 0.6 or z < 0.25
        # reward: stay upright and tall, track forward speed, be smooth and cheap
        r = 1.0 * up[2] + 1.0 * np.exp(-((z - 0.42) / 0.05) ** 2)
        if self.task == "walk":
            r += 2.0 * np.exp(-((v[0] - self.target_vx) / 0.2) ** 2)
        r -= 0.05 * np.sum((action - self.prev_action) ** 2)
        r -= 0.002 * np.sum(self.data.actuator_force ** 2)
        r -= 5.0 * fell
        self.prev_action = action
        trunc = self.steps >= self.max_steps
        return self._obs(), float(r), bool(fell), bool(trunc), {"height": z, "up": up[2], "vx": v[0]}

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.renderer.update_scene(self.data, camera="track")
        return self.renderer.render()

if __name__ == "__main__":
    env = HipV5Env()
    obs, _ = env.reset(seed=0)
    ret, n = 0.0, 0
    for k in range(500):
        obs, r, term, trunc, info = env.step(env.action_space.sample() * 0.3 if gym else np.random.uniform(-0.3, 0.3, 6))
        ret += r; n += 1
        if term or trunc:
            print(f"episode ended at step {n}, return {ret:.1f}, height {info['height']:.3f}"); obs, _ = env.reset(); ret, n = 0.0, 0
    print("ok, obs dim", obs.shape, "finite:", np.isfinite(obs).all())
