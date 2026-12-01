"""
Gymnasium environment for the HipV5 biped (pkg/hipv5.xml).

Tasks
  stand : hold the stand pose, survive random pushes (stepping to catch itself is allowed)
  walk  : walk forward at a commanded speed (and optionally turn) using a gait clock
          terrain="stairs": a staircase ahead (N_STEPS steps, STEP_DEPTH deep, random height per episode).
          Height, foot clearance and the fall check are measured from the ground under the robot.

Control
  The policy outputs 6 values in [-1, 1]. Each is a *residual* added to a reference joint
  trajectory: the stand pose for "stand", a stepping-in-place gait (lateral sway + foot lift)
  for "walk". target = q_ref(phase) + RESIDUAL_SCALE * action -> MuJoCo position servos.
  Starting from a stepping rhythm makes the policy learn real steps instead of sliding.

Observation (37,)  (+5 with height_scan=True: ground height 5..20 cm ahead, relative to the ground under the robot)
  torso up-vector (3), gyro (3), joint pos - stand (6), joint vel * 0.1 (6), previous action (6),
  torso linear velocity in body frame (3), foot contacts (2), gait clock sin/cos (2),
  command [vx, yaw_rate, gait_on] (3), reference joint offset (3, left-leg swing/roll summary)

Physics 500 Hz, policy 50 Hz (FRAME_SKIP = 10).
"""
import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.join(HERE, "pkg", "hipv5.xml")

FRAME_SKIP = 10
DT = 0.002 * FRAME_SKIP                # 0.02 s per policy step
RESIDUAL_SCALE = np.radians(25.0)

# staircase layout (x forward): flat until STAIR_X0, N_STEPS steps up, then a long landing
STAIR_X0, STEP_DEPTH, N_STEPS, LANDING = 0.6, 0.20, 6, 3.0
SCAN_DX = (-0.05, 0.05, 0.10, 0.15, 0.20)   # height-scan points relative to the torso, m (forward)


def stairs_xml(height, xml=DEFAULT_XML):
    """MJCF text of the robot with a staircase of the given step height (0 = flat floor)."""
    src = open(xml).read().replace('meshdir="assets"',
                                   'meshdir="%s"' % os.path.join(os.path.dirname(os.path.abspath(xml)), "assets"))
    if height <= 0:
        return src
    end = STAIR_X0 + N_STEPS * STEP_DEPTH + LANDING
    geoms = []
    for i in range(N_STEPS):            # step i: from STAIR_X0 + i*depth to the far end, top at (i+1)*height
        x_lo = STAIR_X0 + i * STEP_DEPTH
        hx, hz = (end - x_lo) / 2, (i + 1) * height / 2
        geoms.append('<geom name="step%d" type="box" pos="%.4f 0 %.5f" size="%.4f 0.75 %.5f" '
                     'rgba="0.62 0.55 0.48 1" contype="1" conaffinity="15" friction="1.0 0.02 0.001"/>'
                     % (i, x_lo + hx, hz, hx, hz))
    return src.replace('<body name="torso"', "\n    ".join(geoms) + '\n    <body name="torso"', 1)


def ground_height(x, height):
    """Height of the stair surface at forward position x."""
    if height <= 0 or x < STAIR_X0:
        return 0.0
    return height * min(N_STEPS, int((x - STAIR_X0) // STEP_DEPTH) + 1)


# joint order: hip_roll_L, hip_pitch_L, knee_L, hip_roll_R, hip_pitch_R, knee_R
J_ROLL, J_PITCH, J_KNEE = 0, 1, 2


class BipedEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / DT)}

    def __init__(self, task="walk", xml=DEFAULT_XML, render_mode=None, max_steps=1000,
                 cmd_vx=(0.10, 0.30), cmd_yaw=(0.0, 0.0), push=True, push_force=(1.0, 3.0),
                 randomize=True, gait_period=0.5, swing_knee=0.45, swing_hip=0.20,
                 sway_roll=0.06, obs_noise=0.01, mode_switch=True, yaw_zero_prob=0.0,
                 terrain="flat", stair_heights=(0.0, 0.01, 0.015, 0.02, 0.025), stair_start=(-0.5, 0.2),
                 height_scan=False, mode_probs=(0.4, 0.15), seed=None):
        super().__init__()
        assert task in ("stand", "walk")
        self.task = task
        self.terrain, self.stair_heights, self.stair_start = terrain, tuple(stair_heights), stair_start
        self.height_scan = height_scan
        self.mode_probs = mode_probs          # P(walk whole episode), P(stand whole episode); rest = stand -> walk
        if terrain == "stairs":   # one compiled model per step height; reset() picks one
            # repeated heights in stair_heights make them more frequent; each height is compiled once
            self._variants = [(h, mujoco.MjModel.from_xml_string(stairs_xml(h, xml)))
                              for h in sorted(set(self.stair_heights))]
        else:
            self._variants = [(0.0, mujoco.MjModel.from_xml_path(xml))]
        self._variants = [(h, m_, mujoco.MjData(m_)) for h, m_ in self._variants]
        self.stair_h, self.model, self.data = self._variants[0]
        self.render_mode, self.max_steps = render_mode, max_steps
        self.cmd_vx_range, self.cmd_yaw_range = cmd_vx, cmd_yaw
        self.push, self.push_force, self.randomize = push, push_force, randomize
        self.period, self.swing_knee, self.swing_hip, self.sway_roll = gait_period, swing_knee, swing_hip, sway_roll
        self.obs_noise = obs_noise
        self.mode_switch = mode_switch
        self.yaw_zero_prob = yaw_zero_prob
        self.schedule, self.prev_gait = [], 0.0

        m = self.model
        self.key = m.key("stand").id
        self.q_stand = m.key_qpos[self.key][7:].copy()
        self.jlo, self.jhi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()
        self.torso = m.body("torso").id
        self.sites = [m.site("sole_L").id, m.site("sole_R").id]
        self.sid = {s: m.sensor(s).id for s in ("imu_gyro", "torso_up", "torso_vel", "touch_L", "touch_R")}
        # nominal values for domain randomization (identical in every terrain variant except the step geoms)
        self._nominal = {id(m_): (m_.geom_friction.copy(), m_.body_mass.copy(), m_.actuator_gainprm[:, 0].copy(),
                                  m_.actuator_biasprm.copy()) for _, m_, _ in self._variants}

        self.observation_space = spaces.Box(-np.inf, np.inf, (37 + len(SCAN_DX) * height_scan,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        self.renderer = None
        self.np_random_local = np.random.default_rng(seed)
        self._reset_state()

    # ------------------------------------------------------------------ helpers
    def _sensor(self, name):
        i = self.sid[name]
        a = self.model.sensor_adr[i]
        return self.data.sensordata[a:a + self.model.sensor_dim[i]]

    def _reset_state(self):
        self.steps, self.phase = 0, 0.0
        self.prev_action = np.zeros(6)
        self.cmd = np.zeros(3)          # vx, yaw_rate, gait_on
        self.push_timer, self.push_left, self.push_vec = 0, 0, np.zeros(3)

    def set_command(self, vx=None, yaw=None, gait_on=None):
        """Change the command at run time (used by play.py for turning demos)."""
        if vx is not None: self.cmd[0] = vx
        if yaw is not None: self.cmd[1] = yaw
        if gait_on is not None: self.cmd[2] = float(gait_on)

    def q_ref(self):
        """Reference joint targets at the current gait phase."""
        q = self.q_stand.copy()
        if self.cmd[2] < 0.5:
            return q
        s = np.sin(2 * np.pi * self.phase)
        swing_R, swing_L = max(s, 0.0), max(-s, 0.0)   # phase 0-0.5: right leg swings, 0.5-1: left
        roll = -self.sway_roll * s                     # shift torso over the stance foot
        q[[J_ROLL, J_ROLL + 3]] += roll
        q[J_KNEE] += self.swing_knee * swing_L
        q[J_KNEE + 3] += self.swing_knee * swing_R
        q[J_PITCH] -= self.swing_hip * swing_L         # - = thigh forward
        q[J_PITCH + 3] -= self.swing_hip * swing_R
        return q

    def _foot_state(self):
        pos = np.array([self.data.site_xpos[s] for s in self.sites])
        vel = np.zeros((2, 6))
        for k, s in enumerate(self.sites):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, s, vel[k], 0)
        contact = np.array([self._sensor("touch_L")[0] > 0.5, self._sensor("touch_R")[0] > 0.5], float)
        return pos, vel[:, 3:], contact

    def _obs(self):
        d = self.data
        R = d.xmat[self.torso].reshape(3, 3)
        v_body = R.T @ self._sensor("torso_vel")
        _, _, contact = self._foot_state()
        clock = [np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)]
        ref = self.q_ref() - self.q_stand
        obs = np.concatenate([self._sensor("torso_up"), self._sensor("imu_gyro"), d.qpos[7:] - self.q_stand,
                              0.1 * d.qvel[6:], self.prev_action, v_body, contact, clock, self.cmd,
                              ref[[J_ROLL, J_PITCH, J_KNEE]], self.scan()]).astype(np.float32)
        if self.obs_noise > 0:
            obs[:18] += self.np_random_local.normal(0, self.obs_noise, 18).astype(np.float32)
        return obs

    def scan(self, x=None):
        """Terrain heights ahead of the robot relative to the ground under it, in cm (empty if disabled)."""
        if not self.height_scan:
            return np.zeros(0)
        x = self.data.qpos[0] if x is None else x
        g0 = ground_height(x, self.stair_h)
        return np.array([100.0 * (ground_height(x + dx, self.stair_h) - g0) for dx in SCAN_DX])

    def ground(self, x=None):
        """Ground height under forward position x (default: under the torso)."""
        return ground_height(self.data.qpos[0] if x is None else x, self.stair_h)

    def set_stair_height(self, h):
        """Switch to the terrain variant with this step height (play.py demos)."""
        self.stair_h, self.model, self.data = min(self._variants, key=lambda v: abs(v[0] - h))
        self.renderer = None

    def _randomize(self):
        m, r = self.model, self.np_random_local
        self._fric0, self._mass0, self._kp0, self._bias0 = self._nominal[id(m)]
        m.geom_friction[:] = self._fric0
        m.body_mass[:] = self._mass0
        m.actuator_gainprm[:, 0] = self._kp0
        m.actuator_biasprm[:] = self._bias0
        if not self.randomize:
            return
        m.geom_friction[:, 0] = self._fric0[:, 0] * r.uniform(0.7, 1.2)
        m.body_mass[self.torso] = self._mass0[self.torso] * r.uniform(0.9, 1.1)
        k = r.uniform(0.85, 1.15, m.nu)
        m.actuator_gainprm[:, 0] = self._kp0 * k
        m.actuator_biasprm[:, 1] = self._bias0[:, 1] * k

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random_local = np.random.default_rng(seed)
        r = self.np_random_local
        if len(self._variants) > 1 and not (options or {}).get("keep_terrain"):
            self.set_stair_height(self.stair_heights[r.integers(len(self.stair_heights))])
        self._randomize()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)
        self.data.qpos[7:] += r.uniform(-0.03, 0.03, 6)
        if self.terrain == "stairs":
            # start before the stairs or (if the range reaches past STAIR_X0) partway up; on a step, lift the
            # robot so its feet rest on that step
            z0 = self.data.qpos[2]
            for _try in range(30):          # re-draw until no part of the robot starts inside a step
                self.data.qpos[0], self.data.qpos[2] = r.uniform(*self.stair_start), z0
                mujoco.mj_kinematics(self.model, self.data)
                feet_x = [self.data.site_xpos[s_][0] for s_ in self.sites]
                self.data.qpos[2] += max(self.ground(fx) for fx in feet_x) + 0.002
                mujoco.mj_forward(self.model, self.data)
                if all(c.dist > -0.008 for c in self.data.contact[:self.data.ncon]):   # feet settle ~5 mm
                    break
        self.data.qvel[:] = r.uniform(-0.03, 0.03, self.model.nv)
        self._reset_state()
        self.schedule = []                       # list of (step, vx, yaw, gait_on) command changes
        if self.task == "walk":
            def yaw_sample():
                return 0.0 if r.uniform() < self.yaw_zero_prob else r.uniform(*self.cmd_yaw_range)
            walk_cmd = (r.uniform(*self.cmd_vx_range), yaw_sample(), 1.0)
            u = r.uniform()
            p_walk, p_stand = self.mode_probs
            if not self.mode_switch or u < p_walk:  # walk the whole episode, start mid-stride
                self.cmd[:] = walk_cmd
                self.phase = r.uniform(0, 1)
                if self.cmd_yaw_range[1] > self.cmd_yaw_range[0]:   # turning task: change direction mid-walk
                    t = 0
                    for _ in range(2):
                        t += int(r.uniform(3.0, 7.0) / DT)
                        self.schedule.append((t, walk_cmd[0], yaw_sample(), 1.0))
            elif u < p_walk + p_stand:           # stand the whole episode (same policy must stand)
                self.cmd[:] = 0.0
            else:                                # stand, then start walking, maybe stop again
                self.cmd[:] = 0.0
                t_go = int(r.uniform(0.5, 3.0) / DT)
                self.schedule.append((t_go, *walk_cmd))
                if r.uniform() < 0.5:
                    self.schedule.append((t_go + int(r.uniform(5.0, 10.0) / DT), 0.0, 0.0, 0.0))
        self.prev_gait = self.cmd[2]
        self.push_timer = int(r.uniform(1.0, 3.0) / DT)
        self.data.ctrl[:] = self.q_stand
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def _apply_push(self):
        r = self.np_random_local
        if not self.push:
            return
        if self.push_left > 0:
            self.push_left -= 1
            self.data.xfrc_applied[self.torso, :3] = self.push_vec
            if self.push_left == 0:
                self.data.xfrc_applied[self.torso, :3] = 0
                self.push_timer = int(r.uniform(2.0, 4.0) / DT)
            return
        self.push_timer -= 1
        if self.push_timer <= 0:
            ang = r.uniform(0, 2 * np.pi)
            mag = r.uniform(*self.push_force)
            self.push_vec = mag * np.array([np.cos(ang), np.sin(ang), 0.0])
            self.push_left = int(r.uniform(0.05, 0.15) / DT)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        while self.schedule and self.steps >= self.schedule[0][0]:
            _, vx, yaw, g = self.schedule.pop(0)
            self.cmd[:] = [vx, yaw, g]
        if self.cmd[2] > 0.5 and self.prev_gait < 0.5:
            self.phase = 0.0                     # start a gait cycle cleanly from standing
        self.prev_gait = self.cmd[2]
        self._apply_push()
        q_target = np.clip(self.q_ref() + RESIDUAL_SCALE * action, self.jlo, self.jhi)
        self.data.ctrl[:] = q_target
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.cmd[2] > 0.5:
            self.phase = (self.phase + DT / self.period) % 1.0

        reward, info = self._reward(action)
        self.prev_action = action
        up = self._sensor("torso_up")[2]
        z = self.data.qpos[2] - self.ground()
        fell = bool(up < 0.6 or z < 0.25)
        if fell:
            reward -= 10.0
        trunc = self.steps >= self.max_steps
        info.update(height=z, up=up, x=self.data.qpos[0], y=self.data.qpos[1], ground=self.ground())
        return self._obs(), float(reward), fell, bool(trunc), info

    def _reward(self, action):
        d = self.data
        up = self._sensor("torso_up")
        z = d.qpos[2] - self.ground()                       # height above the ground under the robot
        R = d.xmat[self.torso].reshape(3, 3)
        v_body = R.T @ self._sensor("torso_vel")
        yaw_rate = self._sensor("imu_gyro")[2]
        fpos, fvel, contact = self._foot_state()
        torque = d.actuator_force

        rew = {}
        rew["alive"] = 0.5
        rew["upright"] = 1.0 * up[2]
        rew["height"] = 0.5 * np.exp(-((z - 0.42) / 0.04) ** 2)
        rew["smooth"] = -0.05 * np.sum((action - self.prev_action) ** 2)
        rew["torque"] = -0.005 * np.sum(torque ** 2)
        slip = np.sum(contact * np.linalg.norm(fvel[:, :2], axis=1))
        rew["slip"] = -1.0 * slip

        if self.task == "stand" or self.cmd[2] < 0.5:
            rew["still"] = 0.5 * np.exp(-np.sum(v_body[:2] ** 2) / 0.01)
            rew["feet_down"] = 0.3 * np.prod(contact)
            rew["pose"] = -0.2 * np.sum((d.qpos[7:] - self.q_stand) ** 2)
        else:
            rew["vx"] = 2.0 * np.exp(-((v_body[0] - self.cmd[0]) ** 2) / 0.01)
            rew["vy"] = -1.0 * v_body[1] ** 2
            # wide kernel: partial credit for turning partly the right way, so there is a learning signal
            rew["yaw"] = 2.0 * np.exp(-((yaw_rate - self.cmd[1]) ** 2) / 0.25)
            s = np.sin(2 * np.pi * self.phase)
            want_stance = np.array([s >= 0, s < 0], float)     # L stance in first half, R stance in second
            # contact should follow the clock (no double-stance shuffling)
            rew["gait"] = 0.6 * np.mean(contact == want_stance)
            # swing foot lifted 1.5-4 cm
            swing = 1 - want_stance
            ground_f = np.array([self.ground(fpos[0, 0] + 0.03), self.ground(fpos[1, 0] + 0.03)])
            clearance = np.clip(fpos[:, 2] - ground_f - 0.005, 0, 0.03)   # lift above the ground (or step) below
            rew["clearance"] = 10.0 * np.sum(swing * clearance) * (abs(s) > 0.3)
        total = sum(rew.values())
        return total, {"rew_" + k: v for k, v in rew.items()}

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.renderer.update_scene(self.data, camera="track")
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


if __name__ == "__main__":
    for task, terr in (("stand", "flat"), ("walk", "flat"), ("walk", "stairs")):
        env = BipedEnv(task=task, terrain=terr, height_scan=(terr == "stairs"))
        obs, _ = env.reset(seed=0)
        n, ret = 0, 0.0
        for _ in range(300):
            obs, r, term, trunc, info = env.step(np.zeros(6))
            ret += r; n += 1
            if term or trunc:
                break
        print(f"{task}/{terr}: zero-residual policy survived {n} steps ({n*DT:.1f} s), return {ret:.1f}, "
              f"obs {obs.shape}, finite {np.isfinite(obs).all()}")
