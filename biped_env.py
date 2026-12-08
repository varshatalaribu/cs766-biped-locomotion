"""
Gymnasium environment for the HipV5 biped (pkg/hipv5.xml).

This file is Stage 2 of the pipeline: it turns the MuJoCo robot model into a reinforcement-learning
environment with the standard Gymnasium interface:

    obs, info = env.reset(seed=0)                               # start an episode
    obs, reward, fell, truncated, info = env.step(action)       # one 0.02 s control step

Tasks
  stand : hold the stand pose and survive random pushes (taking a step to catch itself is allowed).
  walk  : walk forward at a commanded speed (and optionally turn), following a gait clock.
          With terrain="stairs" a staircase is placed ahead (N_STEPS steps, STEP_DEPTH deep, step height
          drawn per episode). Body height, foot clearance and the fall check are measured from the ground
          under the robot.
  ("turn" and "stairs" in train.py are the walk task with different settings, see train.TASKS.)

Control (residual on a reference gait)
  The policy outputs 6 values in [-1, 1]. Each is added to a reference joint trajectory:
      target = q_ref(phase) + RESIDUAL_SCALE * action   ->  MuJoCo position servos
  q_ref is the stand pose when standing, and a stepping-in-place rhythm (lateral sway + foot lift) when walking.
  Starting from a stepping rhythm makes the policy learn real steps instead of sliding its feet.

Observation (37 values, +5 with height_scan=True), in this order (see OBS):
  torso up-vector (3), gyro (3), joint pos - stand pose (6), joint vel * 0.1 (6), previous action (6),
  torso linear velocity in the body frame (3), foot contacts (2), gait clock sin/cos (2),
  command [vx, yaw_rate, gait_on] (3), reference joint offset of the left leg (3),
  [height scan: ground height 5 cm behind to 20 cm ahead, relative to the ground under the robot, cm (5)]
  The trained policies depend on this exact layout: do not reorder it.

Timing: physics 500 Hz, policy 50 Hz (FRAME_SKIP = 10).

Run this file directly (python biped_env.py) for a quick self-test.
"""
import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.join(HERE, "pkg", "hipv5.xml")   # the robot model built by pkg/build_mjcf.py

# ----------------------------------------------------------------------------- timing and control
FRAME_SKIP = 10                       # physics steps per policy step (the model's timestep is 2 ms)
DT = 0.002 * FRAME_SKIP               # 0.02 s per policy step (50 Hz)
RESIDUAL_SCALE = np.radians(25.0)     # action = +-1  ->  +-25 deg around the reference trajectory

# joint order in qpos[7:], ctrl and actions: hip_roll_L, hip_pitch_L, knee_L, hip_roll_R, hip_pitch_R, knee_R
# (qpos[0:7] is the free-floating torso: x, y, z position + orientation quaternion w, x, y, z)
J_ROLL, J_PITCH, J_KNEE = 0, 1, 2     # index within a leg; add 3 for the right leg

# ----------------------------------------------------------------------------- observation layout
OBS = dict(                           # name -> slice of the observation vector
    up=slice(0, 3), gyro=slice(3, 6), joint_pos=slice(6, 12), joint_vel=slice(12, 18),
    prev_action=slice(18, 24), lin_vel=slice(24, 27), contact=slice(27, 29), clock=slice(29, 31),
    command=slice(31, 34), ref=slice(34, 37), scan=slice(37, None))
OBS_BASE = 37                         # size without the height scan
OBS_NOISY = 18                        # sensor noise is added to the first 18 values (IMU and joints)

# ----------------------------------------------------------------------------- terrain (x is forward)
# flat floor until STAIR_X0, then N_STEPS steps up, then a flat landing long enough that an episode never
# reaches its far end (start <= 1.3 m, 20 s at <= 0.3 m/s)
STAIR_X0, STEP_DEPTH, N_STEPS, LANDING = 0.6, 0.20, 6, 6.0
STAIR_END = STAIR_X0 + N_STEPS * STEP_DEPTH + LANDING
SCAN_DX = (-0.05, 0.05, 0.10, 0.15, 0.20)   # height-scan points relative to the torso, m forward

# ----------------------------------------------------------------------------- reward weights
# Positive weights reward a behaviour, negative weights penalise it. See _reward() for each term.
W = dict(
    alive=0.5, upright=1.0, height=0.5, smooth=-0.05, torque=-0.005, slip=-1.0,   # always
    still=0.5, feet_down=0.3, pose=-0.2,                                          # standing
    vx=2.0, vy=-1.0, yaw=2.0, gait=0.6, clearance=10.0)                           # walking
TARGET_HEIGHT = 0.42                  # torso height above the ground, m
FALL_UP, FALL_HEIGHT = 0.6, 0.25      # fallen if the torso up-vector z < 0.6 or the torso is below 25 cm
FALL_PENALTY = 10.0


def stairs_xml(height, xml=DEFAULT_XML):
    """Return the MJCF (XML) text of the robot with a staircase of the given step height added.

    The staircase is built from N_STEPS overlapping boxes: box i starts at the front edge of step i and runs
    to the far end of the landing, with its top at (i + 1) * height. Seen from above, each box's exposed top
    is one step, and the last box's top is the landing. height <= 0 returns the plain model (flat floor).
    """
    with open(xml) as f:
        src = f.read()
    # The text is compiled from a string (not a file), so MuJoCo cannot resolve the relative mesh folder:
    # point meshdir at the absolute asset folder instead.
    asset_dir = os.path.join(os.path.dirname(os.path.abspath(xml)), "assets")
    src = src.replace('meshdir="assets"', 'meshdir="%s"' % asset_dir)
    if height <= 0:
        return src
    geoms = []
    for i in range(N_STEPS):
        # step i: a box from the front edge of step i to the far end of the landing, top at (i+1) * height
        x_lo = STAIR_X0 + i * STEP_DEPTH
        hx, hz = (STAIR_END - x_lo) / 2, (i + 1) * height / 2      # MuJoCo box sizes are half-lengths
        geoms.append('<geom name="step%d" type="box" pos="%.4f 0 %.5f" size="%.4f 0.75 %.5f" '
                     'rgba="0.62 0.55 0.48 1" contype="1" conaffinity="15" friction="1.0 0.02 0.001"/>'
                     % (i, x_lo + hx, hz, hx, hz))
    # insert the step geoms into the world body, just before the robot's torso body
    return src.replace('<body name="torso"', "\n    ".join(geoms) + '\n    <body name="torso"', 1)


def ground_height(x, height):
    """Height of the terrain surface (m) at forward position x, for stairs with steps of `height` m.

    0 before the stairs, k * height on step k (1..N_STEPS), N_STEPS * height on the landing, 0 past its end.
    This mirrors the geometry built by stairs_xml(), so rewards can be measured from the ground under the robot.
    """
    if height <= 0 or x < STAIR_X0 or x > STAIR_END:
        return 0.0
    return height * min(N_STEPS, int((x - STAIR_X0) // STEP_DEPTH) + 1)


class BipedEnv(gym.Env):
    """The HipV5 biped as a Gymnasium environment (see the module docstring for the task, action and
    observation). One instance simulates one robot; train.py runs many instances in parallel."""
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / DT)}

    def __init__(self, task="walk", xml=DEFAULT_XML, render_mode=None, max_steps=1000,
                 cmd_vx=(0.10, 0.30), cmd_yaw=(0.0, 0.0), push=True, push_force=(1.0, 3.0),
                 randomize=True, gait_period=0.5, swing_knee=0.45, swing_hip=0.20,
                 sway_roll=0.06, obs_noise=0.01, mode_switch=True, yaw_zero_prob=0.0,
                 terrain="flat", stair_heights=(0.0, 0.01, 0.015, 0.02, 0.025), stair_start=(-0.5, 0.2),
                 height_scan=False, mode_probs=(0.4, 0.15), seed=None):
        """
        task           "stand" or "walk"
        max_steps      episode length in policy steps (1000 = 20 s)
        cmd_vx/cmd_yaw ranges the forward-speed (m/s) and turn-rate (rad/s) commands are drawn from
        yaw_zero_prob  probability that a drawn turn command is 0 (straight)
        push*          random torso pushes: on/off and force range, N
        randomize      domain randomization of friction, torso mass and servo gains
        gait_*, swing_*, sway_roll   shape of the reference stepping gait (s, rad)
        obs_noise      standard deviation of the sensor noise added to the IMU and joint observations
        mode_switch    walk task: also train standing and stand -> walk -> stand episodes
        mode_probs     (P walk whole episode, P stand whole episode); the rest is stand -> walk
        terrain        "flat" or "stairs"; stair_heights are drawn per episode (repeats = more often)
        stair_start    range of the starting x position, m (past STAIR_X0 = start partway up)
        height_scan    add the 5 terrain-height inputs to the observation
        seed           seed of the environment's random number generator (reset(seed=...) also sets it)
        """
        super().__init__()
        assert task in ("stand", "walk")
        self.task = task
        self.render_mode, self.max_steps = render_mode, max_steps
        self.cmd_vx_range, self.cmd_yaw_range, self.yaw_zero_prob = cmd_vx, cmd_yaw, yaw_zero_prob
        self.push, self.push_force, self.randomize = push, push_force, randomize
        self.period, self.swing_knee, self.swing_hip, self.sway_roll = gait_period, swing_knee, swing_hip, sway_roll
        self.obs_noise = obs_noise
        self.mode_switch, self.mode_probs = mode_switch, mode_probs
        self.terrain, self.stair_heights, self.stair_start = terrain, tuple(stair_heights), stair_start
        self.height_scan = height_scan

        # One compiled model per step height (repeated heights are compiled once); reset() picks one.
        # Each variant is (step height, MjModel, MjData, nominal parameters). Compiling is slow, so it is done
        # once here rather than on every reset.
        heights = sorted(set(self.stair_heights)) if terrain == "stairs" else [0.0]
        self._variants = []
        for h in heights:
            m = mujoco.MjModel.from_xml_string(stairs_xml(h, xml)) if terrain == "stairs" \
                else mujoco.MjModel.from_xml_path(xml)
            nominal = (m.geom_friction.copy(), m.body_mass.copy(),       # values domain randomization
                       m.actuator_gainprm[:, 0].copy(), m.actuator_biasprm.copy())   # starts from
            self._variants.append((h, m, mujoco.MjData(m), nominal))
        self._use_variant(self._variants[0])

        # names -> ids (identical in every variant: the step geoms are the only difference)
        m = self.model
        self.key = m.key("stand").id                     # the stand keyframe every episode starts from
        self.q_stand = m.key_qpos[self.key][7:].copy()   # the 6 joint angles of the stand pose
        self.jlo, self.jhi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()   # joint limits (skip the free joint)
        self.gear = m.actuator_gear[:, 0].copy()     # ctrl = gear * joint angle (knee belt ratio)
        self.torso = m.body("torso").id
        self.sites = [m.site("sole_L").id, m.site("sole_R").id]
        self.sid = {s: m.sensor(s).id for s in ("imu_gyro", "torso_up", "torso_vel", "touch_L", "touch_R")}

        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_BASE + len(SCAN_DX) * height_scan,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        self.renderer = None
        # All randomness in the environment comes from this one generator, so a seed reproduces an episode.
        self.np_random_local = np.random.default_rng(seed)
        self.schedule, self.prev_gait = [], 0.0
        self._reset_state()

    def _use_variant(self, variant):
        """Make one terrain variant the active model (self.model / self.data)."""
        self.stair_h, self.model, self.data, self._nominal = variant
        self.renderer = None                  # a renderer is tied to one model: make a new one when needed

    def _reset_state(self):
        """Clear the per-episode bookkeeping: step counter, gait phase, last action, command and pushes."""
        self.steps, self.phase = 0, 0.0
        self.prev_action = np.zeros(6)
        self.cmd = np.zeros(3)                                       # vx, yaw_rate, gait_on
        self.push_timer, self.push_left, self.push_vec = 0, 0, np.zeros(3)

    # ================================================================== commands and reference gait
    def set_command(self, vx=None, yaw=None, gait_on=None):
        """Change the command at run time (play.py demos). Arguments left as None keep their value.
        vx: forward speed, m/s; yaw: turn rate, rad/s (+ = left); gait_on: 1 = walk, 0 = stand."""
        if vx is not None:
            self.cmd[0] = vx
        if yaw is not None:
            self.cmd[1] = yaw
        if gait_on is not None:
            self.cmd[2] = float(gait_on)

    def q_ref(self):
        """Reference joint targets at the current gait phase (the stand pose when the gait is off).

        The walking reference is a stepping-in-place rhythm with one full cycle per gait period (0.5 s):
        s = sin(2 pi phase) is > 0 in the first half (right leg swings) and < 0 in the second (left leg swings).
        It only lifts and lowers the feet; moving forward and turning is left for the policy to learn.
        """
        q = self.q_stand.copy()
        if self.cmd[2] < 0.5:
            return q
        s = np.sin(2 * np.pi * self.phase)
        swing_R, swing_L = max(s, 0.0), max(-s, 0.0)   # phase 0-0.5: right leg swings, 0.5-1: left leg
        roll = -self.sway_roll * s                     # lean the torso over the stance foot
        q[[J_ROLL, J_ROLL + 3]] += roll
        q[J_KNEE] += self.swing_knee * swing_L         # bend the swing knee ...
        q[J_KNEE + 3] += self.swing_knee * swing_R
        q[J_PITCH] -= self.swing_hip * swing_L         # ... and bring the swing thigh forward (- = forward)
        q[J_PITCH + 3] -= self.swing_hip * swing_R
        return q

    # ================================================================== sensing
    def _sensor(self, name):
        """Current reading of a named MuJoCo sensor (a view into data.sensordata)."""
        i = self.sid[name]
        a = self.model.sensor_adr[i]
        return self.data.sensordata[a:a + self.model.sensor_dim[i]]

    def _body_velocity(self):
        """Torso linear velocity in the torso frame (x forward, y left).
        The sensor reports it in the world frame; multiplying by R^T rotates it into the torso frame, so
        "forward" means the direction the robot faces even after it has turned."""
        R = self.data.xmat[self.torso].reshape(3, 3)
        return R.T @ self._sensor("torso_vel")

    def _foot_state(self):
        """Sole positions (2, 3), sole linear velocities (2, 3), and contact flags [L, R].
        A foot counts as in contact when its touch sensor reads more than 0.5 N."""
        pos = np.array([self.data.site_xpos[s] for s in self.sites])
        vel = np.zeros((2, 6))                 # mj_objectVelocity returns [angular(3), linear(3)]
        for k, s in enumerate(self.sites):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, s, vel[k], 0)
        contact = np.array([self._sensor("touch_L")[0] > 0.5, self._sensor("touch_R")[0] > 0.5], float)
        return pos, vel[:, 3:], contact

    def _obs(self):
        """Build the observation vector in the order of OBS (see the module docstring)."""
        d = self.data
        _, _, contact = self._foot_state()
        clock = [np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)]   # phase as a smooth circle
        # what the reference gait is doing now. The left leg is enough: both legs share the roll, and the
        # right leg's swing is the same as the left's half a cycle later.
        ref = self.q_ref() - self.q_stand
        obs = np.concatenate([self._sensor("torso_up"), self._sensor("imu_gyro"), d.qpos[7:] - self.q_stand,
                              0.1 * d.qvel[6:], self.prev_action, self._body_velocity(), contact, clock, self.cmd,
                              ref[[J_ROLL, J_PITCH, J_KNEE]], self.scan()]).astype(np.float32)
        if self.obs_noise > 0:                 # simulated sensor noise on the IMU and joint readings
            obs[:OBS_NOISY] += self.np_random_local.normal(0, self.obs_noise, OBS_NOISY).astype(np.float32)
        return obs

    # ================================================================== terrain
    def ground(self, x=None):
        """Ground height under forward position x (default: under the torso)."""
        return ground_height(self.data.qpos[0] if x is None else x, self.stair_h)

    def scan(self, x=None):
        """Terrain heights ahead of the robot relative to the ground under it, cm (empty if disabled).
        E.g. on flat ground [0, 0, 0, 0, 0]; just before a 2 cm step that starts 12 cm ahead [0, 0, 0, 2, 2]."""
        if not self.height_scan:
            return np.zeros(0)
        x = self.data.qpos[0] if x is None else x
        g0 = ground_height(x, self.stair_h)
        return np.array([100.0 * (ground_height(x + dx, self.stair_h) - g0) for dx in SCAN_DX])

    def set_stair_height(self, h):
        """Switch to the terrain variant whose step height is closest to h."""
        self._use_variant(min(self._variants, key=lambda v: abs(v[0] - h)))

    # ================================================================== reset
    def reset(self, seed=None, options=None):
        """Start a new episode and return (first observation, info).

        Order: pick the terrain, randomize the physics, put the robot in the stand pose (with small random
        joint angles and velocities), place it on the stairs if any, pick this episode's commands, and arm
        the first push. Pass options={"keep_terrain": True} to keep the current step height.
        The order of random draws is fixed, so the same seed always gives the same episode.
        """
        super().reset(seed=seed)
        if seed is not None:
            self.np_random_local = np.random.default_rng(seed)
        r = self.np_random_local
        if len(self._variants) > 1 and not (options or {}).get("keep_terrain"):
            self.set_stair_height(self.stair_heights[r.integers(len(self.stair_heights))])
        self._randomize()

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)   # stand pose, standing on the floor
        self.data.qpos[7:] += r.uniform(-0.03, 0.03, 6)                # +-1.7 deg joint noise
        if self.terrain == "stairs":
            self._place_on_stairs()
        self.data.qvel[:] = r.uniform(-0.03, 0.03, self.model.nv)      # small random initial motion

        self._reset_state()
        self.schedule = []                       # (step, vx, yaw, gait_on) command changes, in time order
        if self.task == "walk":
            self._sample_commands()
        self.prev_gait = self.cmd[2]
        self.push_timer = int(r.uniform(1.0, 3.0) / DT)     # first push after 1-3 s
        self.data.ctrl[:] = self.q_stand * self.gear         # servos hold the stand pose until the first step
        mujoco.mj_forward(self.model, self.data)             # update sensors and positions for the new state
        return self._obs(), {}

    def _randomize(self):
        """Restore the nominal model, then (if enabled) randomize friction, torso mass and servo gains.
        Training on many slightly different robots makes the policy robust to modelling errors."""
        m, r = self.model, self.np_random_local
        fric0, mass0, kp0, bias0 = self._nominal
        m.geom_friction[:] = fric0
        m.body_mass[:] = mass0
        m.actuator_gainprm[:, 0] = kp0
        m.actuator_biasprm[:] = bias0
        if not self.randomize:
            return
        m.geom_friction[:, 0] = fric0[:, 0] * r.uniform(0.7, 1.2)          # sliding friction x0.7-1.2
        m.body_mass[self.torso] = mass0[self.torso] * r.uniform(0.9, 1.1)  # torso mass +-10%
        k = r.uniform(0.85, 1.15, m.nu)                                    # each servo's stiffness +-15%
        m.actuator_gainprm[:, 0] = kp0 * k       # position servo: force = kp * ctrl - kp * q - kv * qdot,
        m.actuator_biasprm[:, 1] = bias0[:, 1] * k   # so kp is scaled in both the gain and the bias

    def _place_on_stairs(self):
        """Start before the stairs or partway up: lift the robot so its feet rest on the step below them.
        Re-draw the position (up to 30 times) if any part of the robot would start inside a step."""
        r, d = self.np_random_local, self.data
        z0 = d.qpos[2]
        for _ in range(30):
            d.qpos[0], d.qpos[2] = r.uniform(*self.stair_start), z0
            mujoco.mj_kinematics(self.model, d)                   # compute the feet positions at this x
            feet_x = [d.site_xpos[s][0] for s in self.sites]
            d.qpos[2] += max(self.ground(fx) for fx in feet_x) + 0.002
            mujoco.mj_forward(self.model, d)                      # find contacts at the new position
            if all(c.dist > -0.008 for c in d.contact[:d.ncon]):   # feet may sink ~5 mm as they settle
                break

    def _sample_commands(self):
        """Walk task: pick this episode's command plan.
          walk the whole episode (starting mid-stride; turning tasks change direction twice), or
          stand the whole episode, or
          stand, start walking after 0.5-3 s, and (half the time) stop again 5-10 s later.
        Later command changes go into self.schedule and are applied by _update_command()."""
        r = self.np_random_local

        def yaw_sample():
            """A turn-rate command: 0 with probability yaw_zero_prob, else uniform in cmd_yaw_range."""
            return 0.0 if r.uniform() < self.yaw_zero_prob else r.uniform(*self.cmd_yaw_range)

        vx = r.uniform(*self.cmd_vx_range)
        walk_cmd = (vx, yaw_sample(), 1.0)
        u = r.uniform()
        p_walk, p_stand = self.mode_probs
        if not self.mode_switch or u < p_walk:          # walk the whole episode
            self.cmd[:] = walk_cmd
            self.phase = r.uniform(0, 1)                # start mid-stride
            if self.cmd_yaw_range[1] > self.cmd_yaw_range[0]:   # turning task: two new turn rates later
                t = 0
                for _ in range(2):
                    t += int(r.uniform(3.0, 7.0) / DT)
                    self.schedule.append((t, walk_cmd[0], yaw_sample(), 1.0))
        elif u < p_walk + p_stand:                      # stand the whole episode
            self.cmd[:] = 0.0
        else:                                           # stand, then walk, maybe stop again
            self.cmd[:] = 0.0
            t_go = int(r.uniform(0.5, 3.0) / DT)
            self.schedule.append((t_go, *walk_cmd))
            if r.uniform() < 0.5:
                self.schedule.append((t_go + int(r.uniform(5.0, 10.0) / DT), 0.0, 0.0, 0.0))

    # ================================================================== step
    def step(self, action):
        """Advance the simulation by one control step (0.02 s) with the given action.

        Returns (observation, reward, fell, truncated, info): `fell` ends the episode as a failure,
        `truncated` ends it because max_steps was reached. `info` holds each reward term ("rew_<name>") and the
        torso height, up-vector z, x, y and ground height, for logging.
        """
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        self._update_command()
        self._apply_push()

        # residual control: reference gait + policy correction, kept inside the joint limits
        q_target = np.clip(self.q_ref() + RESIDUAL_SCALE * action, self.jlo, self.jhi)
        self.data.ctrl[:] = q_target * self.gear
        for _ in range(FRAME_SKIP):            # the servos track the target for 10 physics steps
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.cmd[2] > 0.5:                  # the gait clock only runs while walking
            self.phase = (self.phase + DT / self.period) % 1.0

        reward, info = self._reward(action)
        self.prev_action = action
        up = self._sensor("torso_up")[2]       # 1 = upright, 0 = lying on its side
        z = self.data.qpos[2] - self.ground()
        fell = bool(up < FALL_UP or z < FALL_HEIGHT)
        if fell:
            reward -= FALL_PENALTY
        truncated = self.steps >= self.max_steps
        info.update(height=z, up=up, x=self.data.qpos[0], y=self.data.qpos[1], ground=self.ground())
        return self._obs(), float(reward), fell, bool(truncated), info

    def _update_command(self):
        """Apply scheduled command changes; restart the gait clock when walking starts."""
        while self.schedule and self.steps >= self.schedule[0][0]:
            _, vx, yaw, g = self.schedule.pop(0)
            self.cmd[:] = [vx, yaw, g]
        if self.cmd[2] > 0.5 and self.prev_gait < 0.5:
            self.phase = 0.0                   # the first step after standing always starts the same way
        self.prev_gait = self.cmd[2]

    def _apply_push(self):
        """Random horizontal torso pushes: wait 1-3 s (then 2-4 s between pushes), push for 0.05-0.15 s.
        The force is applied through data.xfrc_applied, an external force on the torso body."""
        if not self.push:
            return
        r = self.np_random_local
        if self.push_left > 0:                   # a push is in progress
            self.push_left -= 1
            self.data.xfrc_applied[self.torso, :3] = self.push_vec
            if self.push_left == 0:              # push over: remove the force, schedule the next one
                self.data.xfrc_applied[self.torso, :3] = 0
                self.push_timer = int(r.uniform(2.0, 4.0) / DT)
            return
        self.push_timer -= 1
        if self.push_timer <= 0:                 # start a new push (applied from the next step)
            ang = r.uniform(0, 2 * np.pi)        # random horizontal direction
            mag = r.uniform(*self.push_force)
            self.push_vec = mag * np.array([np.cos(ang), np.sin(ang), 0.0])
            self.push_left = int(r.uniform(0.05, 0.15) / DT)

    # ================================================================== reward
    def _reward(self, action):
        """Sum of the terms below (weights in W). Returns (total, {"rew_<term>": value}).

        exp(-(error / width)^2) terms give a smooth bonus that peaks when the error is 0; squared terms are
        penalties that grow with the error. Standing and walking each add their own terms.
        """
        d = self.data
        up = self._sensor("torso_up")
        z = d.qpos[2] - self.ground()                        # height above the ground under the robot
        v_body = self._body_velocity()
        yaw_rate = self._sensor("imu_gyro")[2]
        fpos, fvel, contact = self._foot_state()

        rew = {}
        # always: stay alive, upright and at the right height; move smoothly and cheaply; don't slide the feet
        rew["alive"] = W["alive"]
        rew["upright"] = W["upright"] * up[2]
        rew["height"] = W["height"] * np.exp(-((z - TARGET_HEIGHT) / 0.04) ** 2)
        rew["smooth"] = W["smooth"] * np.sum((action - self.prev_action) ** 2)
        rew["torque"] = W["torque"] * np.sum(d.actuator_force ** 2)
        rew["slip"] = W["slip"] * np.sum(contact * np.linalg.norm(fvel[:, :2], axis=1))   # speed of feet on the ground

        if self.task == "stand" or self.cmd[2] < 0.5:
            # standing: no drift, both feet down, close to the stand pose
            rew["still"] = W["still"] * np.exp(-np.sum(v_body[:2] ** 2) / 0.01)
            rew["feet_down"] = W["feet_down"] * np.prod(contact)
            rew["pose"] = W["pose"] * np.sum((d.qpos[7:] - self.q_stand) ** 2)
        else:
            # walking: track the commanded speed and turn rate
            rew["vx"] = W["vx"] * np.exp(-((v_body[0] - self.cmd[0]) ** 2) / 0.01)
            rew["vy"] = W["vy"] * v_body[1] ** 2
            # wide kernel: partial credit for turning partly the right way, so there is a learning signal
            rew["yaw"] = W["yaw"] * np.exp(-((yaw_rate - self.cmd[1]) ** 2) / 0.25)
            # foot contacts should follow the clock: L stance in the first half-cycle, R stance in the second
            s = np.sin(2 * np.pi * self.phase)
            want_stance = np.array([s >= 0, s < 0], float)
            rew["gait"] = W["gait"] * np.mean(contact == want_stance)
            # swing foot lifted 0.5-3.5 cm above the ground (or step) just ahead of it, mid-swing only
            swing = 1 - want_stance
            ground_f = np.array([self.ground(fpos[0, 0] + 0.03), self.ground(fpos[1, 0] + 0.03)])
            clearance = np.clip(fpos[:, 2] - ground_f - 0.005, 0, 0.03)
            rew["clearance"] = W["clearance"] * np.sum(swing * clearance) * (abs(s) > 0.3)
        total = sum(rew.values())
        return total, {"rew_" + k: v for k, v in rew.items()}

    # ================================================================== rendering
    def render(self):
        """Return an RGB image (480 x 640) of the robot from the model's tracking camera."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.renderer.update_scene(self.data, camera="track")
        return self.renderer.render()

    def close(self):
        """Free the renderer's graphics resources."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


if __name__ == "__main__":
    # Quick self-test: hold the reference trajectory (zero residual) and check the observations.
    # Without a trained policy the robot falls within a few seconds when walking; that is expected.
    for task, terrain in (("stand", "flat"), ("walk", "flat"), ("walk", "stairs")):
        env = BipedEnv(task=task, terrain=terrain, height_scan=(terrain == "stairs"))
        obs, _ = env.reset(seed=0)
        n, ret = 0, 0.0
        for _ in range(300):
            obs, r, term, trunc, info = env.step(np.zeros(6))
            ret += r
            n += 1
            if term or trunc:
                break
        print(f"{task}/{terrain}: zero-residual policy survived {n} steps ({n * DT:.1f} s), return {ret:.1f}, "
              f"obs {obs.shape}, finite {np.isfinite(obs).all()}")
