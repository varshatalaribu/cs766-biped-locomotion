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
          With terrain="slope" a hill is placed ahead: a ramp up (slope angle drawn per episode), a flat top and a
          ramp down. Uses the same height scan and start positions as the stairs.
          With terrain="snow" the floor is snow: slippery (foot-floor friction drawn per episode from
          snow_friction) and slightly soft (the feet sink a few mm), drawn white.
  jump  : stand, then jump once (or at the times given) and land back in the stand pose. The reference is a
          4-pose jump found by a search over joint-target sequences (JUMP_POSES); the policy learns the corrections,
          mostly for the landing. Rewarded for time with no part of the robot touching the floor and for landing upright.
  flip  : a backflip from standing. Follows the reference take-off found by search (FLIP_PLAN) with a residual
          on top, and has to come down on its feet. The policy is rewarded for rotation accumulated while
          airborne and for standing afterwards, with the standing bonus scaled by how much of the full turn it
          completed - so neither spinning without landing nor landing without spinning pays.
  recover : fall recovery on the original robot. Episodes start with a fall: shoved over from standing in a
          random direction, or dropped in a random lying pose. The policy controls the joints over their whole range
          (not small corrections around a reference) and is rewarded for getting upright and back to standing
          height, with a bonus for standing. No fall check: it has the whole episode to get up.
  ("turn" and "stairs" in train.py are the walk task with different settings, see train.TASKS.)

Control (residual on a reference gait)
  The policy outputs 6 values in [-1, 1]. Each is added to a reference joint trajectory:
      target = q_ref(phase) + RESIDUAL_SCALE * action   ->  MuJoCo position servos
  q_ref is the stand pose when standing, a stepping-in-place rhythm (lateral sway + foot lift) when walking, and
  the jump poses during a jump.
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
# recover task: shove force N, duration s (demos only)
RECOVER_SHOVE = ((2.0, 35.0), (0.1, 0.25))
# Reverse curriculum: an episode starts partway through a fall. The robot is knocked off balance from standing
# and falls freely for a time drawn from RECOVER_FALL_TIME, so the policy sees every stage between "just
# stumbled" (easy to catch) and "flat on the floor" (hard), instead of only the hardest case.
RECOVER_START_H = (0.10, 0.43)        # the fall is stopped when the torso first drops to a height drawn here
RECOVER_KICK = ((0.5, 3.0), (1.0, 7.0))   # torso speed (m/s) and spin (rad/s) that start the fall
# Start mix: standing then shoved, already mid-fall, lying. The shove strength is drawn over the whole
# RECOVER_SHOVE range, so the same policy sees everything from a wobble it can already catch (warm-started from
# the stand policy) to a shove that floors it - the easy cases are what the hard ones are built on.
RECOVER_STARTS = (0.6, 0.25, 0.15)
# Balanced crouches: (torso pitch, 6 joint angles), found by searching for poses that stand only on the soles
# with the centre of mass over the feet, from standing down to a 23 cm crouch (see README).
# ----------------------------------------------------------------------------- backflip
# Reference take-off found by a cross-entropy search from standing: [6 joint angles (deg), seconds to move there].
# Tuned inside this environment at the policy's own 50 Hz. The tuck matters: folding the legs in mid-air cuts
# the robot's pitch inertia to ~57% of standing, so the same push off the ground spins it 1.75x faster. Without
# a tuck the best take-off found turns ~245 deg; with one it turns ~377 deg, past the 360 a flip needs. Open
# loop it still lands on its back, so the policy has to keep the turn and come down on its feet.
FLIP_PLAN = np.array([
    [  30.0, -45.0, 117.7,   4.5, -27.7, 113.8, 0.020],   # crouch
    [ -17.1,  45.0,   0.0,  -2.3,  45.0,   0.2, 0.400],   # drive up and back
    [  30.0, -45.0, 180.0, -30.0, -45.0, 129.7, 0.128],   # tuck: fold the legs in to spin faster
    [  30.0, -45.0, 180.0, -16.5, -40.2, 180.0, 0.394],   # hold the tuck through the turn
    [  30.0, -20.0,  62.1,  17.2, -26.4,  84.0, 0.121],   # open out
    [  28.7, -38.9,  42.6, -26.3, -21.4,  13.6, 0.400]])  # reach for the ground
FLIP_PLAN_Q = np.radians(FLIP_PLAN[:, :6])
FLIP_PLAN_N = np.maximum(1, np.round(FLIP_PLAN[:, 6] / DT)).astype(int)
FLIP_START = 10                       # policy steps of standing still before the take-off begins
FLIP_PLAN_END = FLIP_START + int(FLIP_PLAN_N.sum())
FLIP_SCALE = np.radians(45.0)         # how far the policy can move each joint from the reference
FLIP_TURN = 360.0                     # degrees in a full flip
FLIP_MIN_H = 0.22                     # torso must be this high for rotation to count as a flip, m

RECOVER_SCALE = np.radians(45.0)      # how far the policy can move each joint from the reference
# Reference get-up motion for the ORIGINAL robot, found by a cross-entropy search from a face-down start
# (see README): 10 joint-target waypoints, each [6 joint angles (deg), seconds to move there]. Played open loop
# it rolls the robot upright into a low crouch (torso 11.5 cm, fully upright, held ~0.7 s) and then throws it up
# to 48 cm - past standing height - and topples backwards. The policy adds +-RECOVER_SCALE on top and has to
# turn that overshoot into a landing on its feet.
RECOVER_PLAN = np.array([
    [  30.0,   45.0,  180.0,   62.0,  -45.0,  175.0,  0.80],
    [ -90.0,  -45.0,    0.0,   84.7,   45.0,   36.5,  0.04],
    [ -90.0,   43.2,  147.4,  -30.0,  -33.9,   25.6,  0.46],
    [ -20.2,  -45.0,  155.8,   90.0,   42.5,    0.0,  0.80],
    [ -90.0,   38.4,    0.0,   90.0,   45.0,    0.0,  0.67],
    [ -40.7,  -45.0,   24.6,  -30.0,   15.7,    0.0,  0.04],
    [  30.0,  -15.9,  180.0,   90.0,   45.0,   69.6,  0.80],
    [ -22.3,  -45.0,  162.6,   86.1,   45.0,  180.0,  0.80],
    [ -90.0,   30.5,  180.0,   90.0,   45.0,    0.0,  0.04],
    [  30.0,   45.0,   50.3,  -30.0,   45.0,   53.1,  0.04]])
RECOVER_PLAN_Q = np.radians(RECOVER_PLAN[:, :6])
RECOVER_PLAN_N = np.maximum(1, np.round(RECOVER_PLAN[:, 6] / DT)).astype(int)   # policy steps per waypoint
RECOVER_PLAN_END = int(RECOVER_PLAN_N.sum())                                    # 224 steps = 4.5 s
RECOVER_LAND = 25                     # grace steps after the reference ends before leaving the ground is penalised
RECOVER_MIN_H = 0.15                  # torso height that counts as "still down": no height reward below it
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
W.update(air=10.0, rise=50.0, land=2.0,   # jumping: per step fully off the ground, per m of torso rise;
         hop=-5.0, settle=1.0,            # landing: both feet down, no extra hops, body still
         level=2.0, spin=-0.05, symmetry=-2.0)   # natural jump style: torso level, no tumbling, legs in step
NO_JUMP_PENALTY = 30.0
W.update(flip_turn=120.0, flip_land=8.0)   # backflip: rotation while airborne, landing on both feet
W.update(rec_height=2.0, rec_feet=1.5, rec_stand=6.0, rec_air=-1.0)   # recover: height, feet, standing, hops               # a scheduled jump that never left the ground
TARGET_HEIGHT = 0.42                  # torso height above the ground, m
FALL_UP, FALL_HEIGHT = 0.6, 0.25      # fallen if the torso up-vector z < 0.6 or the torso is below 25 cm
FALL_PENALTY = 10.0

# ----------------------------------------------------------------------------- jump reference
# Found by a cross-entropy search over 4 symmetric joint-target poses (each held for a fixed time, then the stand
# pose): straighten the knees to push off, tuck in the air, swing the legs forward for the landing. Open loop it
# leaves the ground for ~0.1-0.15 s and rises ~6 cm but rarely lands upright; the policy learns the corrections.
# Each pose: (hip roll of the left leg, rad [the right leg mirrors it], hip pitch, rad, knee, rad, policy steps)
# Two jump styles. "search": the first search (higher, but the torso leans back, the legs kick forward and pinch
# inward). "natural": a second search constrained to a squat jump (legs parallel, torso kept within ~10 deg of
# level, feet under the body). jump_style picks one; trained models keep the style they were trained with.
JUMP_STYLES = {
    "search": ((-0.4037, -0.5201, 0.0, 2), (-0.4704, -0.2305, 0.0, 6),
               (-0.3791, 0.5888, 1.7069, 8), (-0.2667, -0.7854, 0.0, 5)),
    "natural": ((0.0, -0.1743, 0.9352, 4), (0.0, 0.3602, 0.4148, 5), (0.0, 0.2372, 0.475, 5), (0.0, 0.7854, 0.2959, 6)),
}
JUMP_POSES = JUMP_STYLES["search"]
JUMP_STEPS = sum(p[3] for p in JUMP_POSES)          # 21 steps = 0.42 s of jump reference (search style)
LAND_STEPS = 25                                      # then 0.5 s of landing before standing rewards return
JUMP_BASE = 0.44                                     # torso height in the stand pose (~0.436 m), m
LAND_GRACE = 3                                       # landing steps before hops are penalised (the main flight ends)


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


# ----------------------------------------------------------------------------- snow
SNOW_SOLREF = "0.03 1"                # softer contact than the default 0.01: feet sink a few mm into the snow
SNOW_SOLIMP = "0.6 0.95 0.006 0.5 2"


def snow_xml(friction, xml=DEFAULT_XML):
    """Return the MJCF text of the robot on a snow floor: white, softer, with foot-floor friction `friction`.
    MuJoCo uses the larger of two touching geoms' frictions, so the soles get the snow friction too
    (normal floor and soles: 1.0; packed snow ~0.3-0.4; icy snow ~0.15-0.2)."""
    src = stairs_xml(0.0, xml)
    src = src.replace('<material name="grid" texture="grid" texrepeat="4 4" reflectance="0.1"/>',
                      '<texture name="snow" type="2d" builtin="flat" mark="random" random="0.25" rgb1="0.66 0.70 0.76" '
                      'markrgb="0.52 0.57 0.66" width="1024" height="1024"/>\n'
                      '    <material name="grid" texture="snow" texrepeat="6 6" reflectance="0.0"/>', 1)
    mu = 'friction="%.3f 0.02 0.001"' % friction
    src = src.replace('<geom name="floor" type="plane" size="5 5 0.05" material="grid" contype="1" conaffinity="15" '
                      'friction="1.0 0.02 0.001"/>',
                      '<geom name="floor" type="plane" size="5 5 0.05" material="grid" contype="1" conaffinity="15" '
                      '%s solref="%s" solimp="%s"/>' % (mu, SNOW_SOLREF, SNOW_SOLIMP), 1)
    for side in "LR":
        a = 'size="0.02800 0.02650 0.00490" friction="1.0 0.02 0.001"/>'
        i = src.index('<geom name="sole_%s"' % side)
        j = src.index(a, i)
        src = src[:j] + a.replace('friction="1.0 0.02 0.001"', mu) + src[j + len(a):]
    assert src.count(mu) == 3, "snow_xml: floor/sole geoms not found in the model"
    return src


# ----------------------------------------------------------------------------- slope (a hill: up, flat top, down)
SLOPE_X0, RAMP_LEN, TOP_LEN = 0.6, 1.0, 0.8   # ramp start, horizontal length of each ramp, flat top length, m


def slope_xml(angle_deg, xml=DEFAULT_XML):
    """Return the MJCF text of the robot with a hill ahead: a ramp up at angle_deg, a flat top, a ramp down.
    Each ramp is a thin box tilted so its top face runs from the floor to the top; the top is a box standing on
    the floor."""
    src = stairs_xml(0.0, xml)
    if angle_deg <= 0:
        return src
    th = np.radians(angle_deg)
    H = RAMP_LEN * np.tan(th)                       # height of the top, m
    half_len, b = np.hypot(RAMP_LEN, H) / 2, 0.02   # ramp half-length along the slope, half-thickness
    style = 'rgba="0.62 0.55 0.48 1" contype="1" conaffinity="15" friction="1.0 0.02 0.001"'
    geoms = []
    for name, x_mid, sgn in (("ramp_up", SLOPE_X0 + RAMP_LEN / 2, 1),
                             ("ramp_down", SLOPE_X0 + RAMP_LEN + TOP_LEN + RAMP_LEN / 2, -1)):
        n = np.array([-sgn * np.sin(th), 0.0, np.cos(th)])        # normal of the ramp surface
        c = np.array([x_mid, 0.0, H / 2]) - b * n                  # box centre: half a thickness below the surface
        phi = -sgn * th                                            # rotation about y (+x tilts up for phi < 0)
        geoms.append('<geom name="%s" type="box" pos="%.4f 0 %.5f" quat="%.6f 0 %.6f 0" size="%.4f 0.75 %.4f" %s/>'
                     % (name, c[0], c[2], np.cos(phi / 2), np.sin(phi / 2), half_len, b, style))
    geoms.append('<geom name="hill_top" type="box" pos="%.4f 0 %.5f" size="%.4f 0.75 %.5f" %s/>'
                 % (SLOPE_X0 + RAMP_LEN + TOP_LEN / 2, H / 2, TOP_LEN / 2, H / 2, style))
    return src.replace('<body name="torso"', "\n    ".join(geoms) + '\n    <body name="torso"', 1)


def slope_height(x, angle_deg):
    """Height of the hill surface (m) at forward position x, for the hill built by slope_xml(angle_deg)."""
    if angle_deg <= 0:
        return 0.0
    t = np.tan(np.radians(angle_deg))
    H = RAMP_LEN * t
    x1, x2, x3 = SLOPE_X0 + RAMP_LEN, SLOPE_X0 + RAMP_LEN + TOP_LEN, SLOPE_X0 + 2 * RAMP_LEN + TOP_LEN
    if x <= SLOPE_X0 or x >= x3:
        return 0.0
    if x < x1:
        return (x - SLOPE_X0) * t
    if x <= x2:
        return H
    return (x3 - x) * t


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
                 height_scan=False, mode_probs=(0.4, 0.15), jump_time=(0.6, 2.0), jump_prob=0.9, jump_style="search",
                 snow_friction=(0.2, 0.3, 0.4, 0.6), slope_angles=(0.0, 4.0, 6.0, 8.0, 10.0), seed=None):
        """
        task           "stand", "walk" or "jump"
        max_steps      episode length in policy steps (1000 = 20 s)
        cmd_vx/cmd_yaw ranges the forward-speed (m/s) and turn-rate (rad/s) commands are drawn from
        yaw_zero_prob  probability that a drawn turn command is 0 (straight)
        push*          random torso pushes: on/off and force range, N
        randomize      domain randomization of friction, torso mass and servo gains
        gait_*, swing_*, sway_roll   shape of the reference stepping gait (s, rad)
        obs_noise      standard deviation of the sensor noise added to the IMU and joint observations
        mode_switch    walk task: also train standing and stand -> walk -> stand episodes
        mode_probs     (P walk whole episode, P stand whole episode); the rest is stand -> walk
        terrain        "flat", "stairs" or "snow"; stair_heights are drawn per episode (repeats = more often)
        snow_friction  terrain="snow": foot-floor friction values, one drawn per episode
        slope_angles   terrain="slope": hill angles in degrees, one drawn per episode (stair_start sets the start)
        stair_start    range of the starting x position, m (past STAIR_X0 = start partway up)
        height_scan    add the 5 terrain-height inputs to the observation
        jump_time      jump task: range of the jump start time, s; jump_prob: share of episodes with a jump
        jump_style     jump task: "search" or "natural" reference poses (JUMP_STYLES)
        seed           seed of the environment's random number generator (reset(seed=...) also sets it)
        """
        super().__init__()
        assert task in ("stand", "walk", "jump", "recover", "flip")
        self.task = task
        self.render_mode, self.max_steps = render_mode, max_steps
        self.cmd_vx_range, self.cmd_yaw_range, self.yaw_zero_prob = cmd_vx, cmd_yaw, yaw_zero_prob
        self.push, self.push_force, self.randomize = push, push_force, randomize
        self.period, self.swing_knee, self.swing_hip, self.sway_roll = gait_period, swing_knee, swing_hip, sway_roll
        self.obs_noise = obs_noise
        self.mode_switch, self.mode_probs = mode_switch, mode_probs
        self.terrain, self.stair_heights, self.stair_start = terrain, tuple(stair_heights), stair_start
        self.height_scan = height_scan
        self.jump_time, self.jump_prob = jump_time, jump_prob
        self.jump_style = jump_style
        self.jump_poses = JUMP_STYLES[jump_style]
        self.jump_steps = sum(p[3] for p in self.jump_poses)   # length of the jump reference, policy steps

        # One compiled model per step height (repeated heights are compiled once); reset() picks one.
        # Each variant is (step height, MjModel, MjData, nominal parameters). Compiling is slow, so it is done
        # once here rather than on every reset.
        # (For snow, each variant is one friction value instead, and the "step height" slot holds that friction.)
        # (For slope, it holds the hill angle in degrees.)
        self.snow_friction, self.slope_angles = tuple(snow_friction), tuple(slope_angles)
        heights = sorted(set(self.stair_heights)) if terrain == "stairs" else \
            sorted(set(self.snow_friction)) if terrain == "snow" else \
            sorted(set(self.slope_angles)) if terrain == "slope" else [0.0]
        self._variants = []
        for h in heights:
            m = mujoco.MjModel.from_xml_string(stairs_xml(h, xml)) if terrain == "stairs" \
                else mujoco.MjModel.from_xml_string(snow_xml(h, xml)) if terrain == "snow" \
                else mujoco.MjModel.from_xml_string(slope_xml(h, xml)) if terrain == "slope" \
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
        # action scale per joint: the corrections around the reference. recover: the whole joint range
        # (action +-1 reaches the farther joint limit from the stand pose)
        # recover needs a wider range than walking (the legs must reach far from the stand pose), but not the
        # whole joint range: with the full range the exploration noise alone is tens of degrees per step and
        # knocks the robot over before it can learn anything.
        self.residual_scale = np.full(6, RECOVER_SCALE if task == "recover" else
                                      FLIP_SCALE if task == "flip" else RESIDUAL_SCALE)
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
        self.snow_mu, self.slope_deg = None, 0.0
        if self.terrain == "snow":            # the slot holds the friction: the snow floor itself is flat
            self.snow_mu, self.stair_h = self.stair_h, 0.0
        if self.terrain == "slope":           # the slot holds the hill angle
            self.slope_deg, self.stair_h = self.stair_h, 0.0
        self.renderer = None                  # a renderer is tied to one model: make a new one when needed

    def _reset_state(self):
        """Clear the per-episode bookkeeping: step counter, gait phase, last action, command and pushes."""
        self.steps, self.phase = 0, 0.0
        self.prev_action = np.zeros(6)
        self.cmd = np.zeros(3)                                       # vx, yaw_rate, gait_on
        self.push_timer, self.push_left, self.push_vec = 0, 0, np.zeros(3)
        self.jump_queue = []                 # steps at which a jump starts (jump task)
        self.jump_t = -1                     # steps since the current jump started (-1 = not jumping)
        self.air_steps = 0                   # steps fully off the ground in the current jump
        self.shove = None                    # recover task: (first step, last step, force vector)
        self.prev_z = 0.0                    # recover task: torso height one step ago (progress reward)
        self.recover_q0 = self.q_stand.copy()   # recover task: joint angles the reference starts from
        self.flip_rot = 0.0                  # flip task: degrees of torso rotation accumulated while airborne
        self.flip_prev_ang = None
        self._flip_rot_prev = 0.0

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
        if self.task == "flip":                    # hold still, take off along the reference, then stand pose
            t = self.steps - FLIP_START
            if t < 0 or self.steps >= FLIP_PLAN_END:
                return q
            k, t0 = 0, 0
            while t >= t0 + FLIP_PLAN_N[k]:
                t0 += FLIP_PLAN_N[k]; k += 1
            prev = q if k == 0 else FLIP_PLAN_Q[k - 1]
            return prev + (FLIP_PLAN_Q[k] - prev) * (t - t0 + 1) / FLIP_PLAN_N[k]
        if self.task == "recover":                 # follow the reference get-up, then hold the stand pose
            t = self.steps
            if t >= RECOVER_PLAN_END:
                return q
            k, t0 = 0, 0
            while t >= t0 + RECOVER_PLAN_N[k]:
                t0 += RECOVER_PLAN_N[k]; k += 1
            prev = self.recover_q0 if k == 0 else RECOVER_PLAN_Q[k - 1]
            return prev + (RECOVER_PLAN_Q[k] - prev) * (t - t0 + 1) / RECOVER_PLAN_N[k]
        if 0 <= self.jump_t < self.jump_steps:         # during a jump: the current jump pose
            k = self.jump_t
            for roll, pitch, knee, n in self.jump_poses:
                if k < n:
                    q[:] = [roll, pitch, knee, -roll, pitch, knee]
                    return q
                k -= n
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

    def airborne(self):
        """True when no part of the robot touches the floor (geom 0) -- a real jump, not just feet in the air."""
        return not any((c.geom1 == 0 or c.geom2 == 0) and c.dist < 0.001 for c in self.data.contact[:self.data.ncon])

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
        return self._ground_at(self.data.qpos[0] if x is None else x)

    def _ground_at(self, x):
        """Terrain height at forward position x for the current terrain (stairs, hill or flat)."""
        if self.slope_deg > 0:
            return slope_height(x, self.slope_deg)
        return ground_height(x, self.stair_h)

    def scan(self, x=None):
        """Terrain heights ahead of the robot relative to the ground under it, cm (empty if disabled).
        E.g. on flat ground [0, 0, 0, 0, 0]; just before a 2 cm step that starts 12 cm ahead [0, 0, 0, 2, 2]."""
        if not self.height_scan:
            return np.zeros(0)
        x = self.data.qpos[0] if x is None else x
        g0 = self._ground_at(x)
        return np.array([100.0 * (self._ground_at(x + dx) - g0) for dx in SCAN_DX])

    def set_slope(self, angle_deg):
        """terrain="slope": switch to the hill variant whose angle is closest to angle_deg."""
        self._use_variant(min(self._variants, key=lambda v: abs(v[0] - angle_deg)))

    def set_snow_friction(self, mu):
        """terrain="snow": switch to the snow variant whose friction is closest to mu."""
        self._use_variant(min(self._variants, key=lambda v: abs(v[0] - mu)))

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
            if self.terrain == "snow":
                self.set_snow_friction(self.snow_friction[r.integers(len(self.snow_friction))])
            elif self.terrain == "slope":
                self.set_slope(self.slope_angles[r.integers(len(self.slope_angles))])
            else:
                self.set_stair_height(self.stair_heights[r.integers(len(self.stair_heights))])
        self._randomize()

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)   # stand pose, standing on the floor
        self.data.qpos[7:] += r.uniform(-0.03, 0.03, 6)                # +-1.7 deg joint noise
        if self.terrain in ("stairs", "slope"):
            self._place_on_stairs()
        self.data.qvel[:] = r.uniform(-0.03, 0.03, self.model.nv)      # small random initial motion

        self._reset_state()
        self.schedule = []                       # (step, vx, yaw, gait_on) command changes, in time order
        if self.task == "walk":
            self._sample_commands()
        elif self.task == "jump" and r.uniform() < self.jump_prob:
            self.jump_queue = [int(r.uniform(*self.jump_time) / DT)]
        self.prev_gait = self.cmd[2]
        self.push_timer = int(r.uniform(1.0, 3.0) / DT)     # first push after 1-3 s
        self.data.ctrl[:] = self.q_stand * self.gear         # servos hold the stand pose until the first step
        if self.task == "recover":
            self.push_timer = 10 ** 9                        # no pushes: the episode starts mid-fall
            self._drop_lying()                  # always start lying face down, as the reference expects
            self.recover_q0 = self.data.qpos[7:].copy()
        mujoco.mj_forward(self.model, self.data)             # update sensors and positions for the new state
        return self._obs(), {}

    def schedule_shove(self, at_step, force=None, angle=None):
        """recover task: shove the torso horizontally (random direction unless angle, rad, world frame)."""
        r = self.np_random_local
        (f_lo, f_hi), (d_lo, d_hi) = RECOVER_SHOVE
        ang = r.uniform(-np.pi, np.pi) if angle is None else angle
        f = r.uniform(f_lo, f_hi) if force is None else force
        self.shove = (at_step, at_step + int(r.uniform(d_lo, d_hi) / DT), f * np.array([np.cos(ang), np.sin(ang), 0.0]))

    def _start_mid_fall(self):
        """recover task: knock the robot off balance from standing and let it fall until the torso drops to a
        randomly drawn height, so episode starts are spread evenly between a stumble (easy to catch) and lying
        flat (hard) rather than bunched at the end of the fall (reverse curriculum)."""
        r, m, d = self.np_random_local, self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, self.key)
        d.qpos[7:] += r.uniform(-0.05, 0.05, 6)
        d.qvel[:] = 0
        ang = r.uniform(-np.pi, np.pi)
        (v_lo, v_hi), (w_lo, w_hi) = RECOVER_KICK
        v = r.uniform(v_lo, v_hi)
        d.qvel[:2] = [v * np.cos(ang), v * np.sin(ang)]              # shoved sideways
        d.qvel[3:6] = r.uniform(-1, 1, 3) * r.uniform(w_lo, w_hi)    # and tipped over
        d.ctrl[:] = self.q_stand * self.gear                          # the servos keep holding the stand pose
        h_stop = r.uniform(*RECOVER_START_H)
        for _ in range(1500):                                         # at most 3 s of falling
            if d.qpos[2] <= h_stop:
                break
            mujoco.mj_step(m, d)
        d.qvel[:] *= r.uniform(0.0, 1.0)      # some starts have already slowed down, others are still falling fast

    def _drop_lying(self):
        """recover task: lay the robot face down and let it settle - the start the reference get-up assumes.
        The torso tilt and heading vary a little so the policy cannot memorise one exact start."""
        r, m, d = self.np_random_local, self.model, self.data
        qt, qy = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(qt, np.array([1.0, 0.0, 0.0]), r.normal(0, 0.05))
        mujoco.mju_axisAngle2Quat(qy, np.array([0.0, 1.0, 0.0]), np.pi / 2 + r.normal(0, 0.05))
        mujoco.mju_mulQuat(d.qpos[3:7], qt, qy)
        qz = np.zeros(4)
        mujoco.mju_axisAngle2Quat(qz, np.array([0.0, 0.0, 1.0]), r.uniform(-np.pi, np.pi))
        mujoco.mju_mulQuat(d.qpos[3:7], qz, d.qpos[3:7].copy())
        d.qpos[7:] = self.q_stand + r.uniform(-0.03, 0.03, 6)
        d.qpos[2] = 0.25
        d.qvel[:] = 0
        d.ctrl[:] = d.qpos[7:] * self.gear
        for _ in range(600):
            mujoco.mj_step(m, d)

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
        self._update_jump()
        self._apply_push()
        if self.shove is not None:             # recover task: the shove that knocks the robot over
            on = self.shove[0] <= self.steps < self.shove[1]
            self.data.xfrc_applied[self.torso, :3] = self.shove[2] if on else 0.0
            if self.steps >= self.shove[1]:
                self.shove = None

        # residual control: reference gait + policy correction, kept inside the joint limits
        q_target = np.clip(self.q_ref() + self.residual_scale * action, self.jlo, self.jhi)
        self.data.ctrl[:] = q_target * self.gear
        for _ in range(FRAME_SKIP):            # the servos track the target for 10 physics steps
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.cmd[2] > 0.5:                  # the gait clock only runs while walking
            self.phase = (self.phase + DT / self.period) % 1.0
        if self.jump_t >= 0:                   # during a jump the clock shows its progress (0 -> 1)
            self.air_steps += self.airborne() and self._sensor("torso_up")[2] > 0.8
            self.phase = min(1.0, (self.jump_t + 1) / self.jump_steps)
        if self.task == "flip":
            self.phase = min(1.0, max(0.0, (self.steps - FLIP_START) / max(1, FLIP_PLAN_END - FLIP_START)))
            # Rotation counts only while genuinely in the air (clear of the floor AND above FLIP_MIN_H), and it
            # is summed SIGNED, so rocking back and forth cancels out instead of adding up. Both matter: with an
            # absolute per-step sum and no height gate, the policy learned to thrash on the ground and collected
            # 2400 "degrees" without ever leaving it.
            R = self.data.xmat[self.torso].reshape(3, 3)
            ang = np.arctan2(-R[2, 0], R[2, 2])        # torso pitch
            if self.airborne() and self.data.qpos[2] > FLIP_MIN_H:
                if self.flip_prev_ang is not None:
                    d_ang = (ang - self.flip_prev_ang + np.pi) % (2 * np.pi) - np.pi
                    self.flip_rot += np.degrees(d_ang)
                self.flip_prev_ang = ang
            else:
                self.flip_prev_ang = None

        reward, info = self._reward(action)
        self.prev_action = action
        up = self._sensor("torso_up")[2]       # 1 = upright, 0 = lying on its side
        z = self.data.qpos[2] - self.ground()
        # recover and flip run to the end of the episode: both spend time upside down on purpose
        fell = bool(up < FALL_UP or z < FALL_HEIGHT) and self.task not in ("recover", "flip")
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

    def _update_jump(self):
        """Start a queued jump; end the jump window jump_steps + LAND_STEPS after it started."""
        if self.jump_t >= 0:
            self.jump_t += 1
            if self.jump_t >= self.jump_steps + LAND_STEPS:
                self.jump_t, self.phase = -1, 0.0
        if self.jump_t < 0 and self.jump_queue and self.steps >= self.jump_queue[0]:
            self.jump_queue.pop(0)
            self.jump_t, self.air_steps = 0, 0

    def set_jump_progress(self, p):
        """Put the jump bookkeeping at progress p in [0, 1] (p < 0: not jumping). Used to sample observation
        statistics for a warm start (train.py), not during normal episodes."""
        self.jump_t = -1 if p < 0 else int(p * self.jump_steps)
        self.phase = 0.0 if p < 0 else p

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

        if self.task == "flip":
            # Backflip: paid for turning while airborne, and for standing afterwards scaled by how much of the
            # turn was completed, so spinning without landing and landing without spinning both pay little.
            del rew["height"], rew["upright"], rew["alive"]
            # Rotation is paid up to one full turn and no further: uncapped, the policy found it could bank a
            # second flip (811 deg) more easily than landing the first, and spun twice before crashing.
            spun = min(abs(self.flip_rot), FLIP_TURN)   # net turn in one direction, either way round
            turn = spun / FLIP_TURN
            rew["flip_turn"] = W["flip_turn"] * (spun - self._flip_rot_prev) / FLIP_TURN
            self._flip_rot_prev = spun
            if self.steps > FLIP_PLAN_END:
                # mean of the two foot contacts, not the product: landing on one foot still earns something,
                # so there is a gradient towards getting the second one down
                rew["flip_land"] = (W["flip_land"] * turn * np.exp(-((z - TARGET_HEIGHT) / 0.06) ** 2)
                                    * max(0.0, up[2]) ** 3 * float(np.mean(contact)))
        elif self.task == "recover":
            # Getting up. No credit for lying or propping: the height reward starts at RECOVER_MIN_H, and the
            # upright/alive terms are replaced, so a comfortable half-collapsed pose is worth nothing.
            del rew["height"], rew["upright"], rew["alive"]
            standing = up[2] > 0.9 and z > 0.38
            feet_only = bool(np.all(contact)) and z > RECOVER_MIN_H
            rew["rec_height"] = W["rec_height"] * np.clip((z - RECOVER_MIN_H) / (TARGET_HEIGHT - RECOVER_MIN_H), 0.0, 1.0)
            rew["rec_feet"] = W["rec_feet"] * feet_only * max(0.0, up[2])   # weight on both feet, torso upright
            # up[2] cubed, not linear: a 40 deg lean keeps 77% of a linear bonus but only 45% of this one, so
            # there is a real gradient from "standing but tilted back" to "standing straight"
            rew["rec_stand"] = (W["rec_stand"] * np.exp(-((z - TARGET_HEIGHT) / 0.06) ** 2)
                                * max(0.0, up[2]) ** 3 * np.prod(contact))
            if self.steps > RECOVER_PLAN_END + RECOVER_LAND:      # once the get-up is over, stay on the ground
                rew["rec_air"] = W["rec_air"] * self.airborne()
            # progress: paid for gaining height, so staying put earns nothing however comfortable the pose
            self.prev_z = z
            if standing:
                rew["still"] = W["still"] * np.exp(-np.sum(v_body[:2] ** 2) / 0.01)
                rew["feet_down"] = W["feet_down"] * np.prod(contact)
                rew["pose"] = W["pose"] * np.sum((d.qpos[7:] - self.q_stand) ** 2)
        elif self.task == "jump" and self.jump_t >= 0:
            # jumping: no height or stillness targets. During the jump poses, reward time fully off the ground and
            # the torso rising; during the landing, reward both feet down (without this the policy learned to keep
            # making small extra hops after landing to collect more airtime reward)
            del rew["height"]
            if self.jump_t < self.jump_steps:
                rew["air"] = W["air"] * (self.airborne() and up[2] > 0.8)
                rew["rise"] = W["rise"] * max(0.0, z - JUMP_BASE)      # above the stand pose's height
            else:
                rew["land"] = W["land"] * np.prod(contact)
                if self.jump_t >= self.jump_steps + LAND_GRACE:
                    # landing: leaving the ground again costs points, and settling still earns them
                    rew["hop"] = W["hop"] * self.airborne()
                    rew["settle"] = W["settle"] * np.exp(-(np.sum(v_body[:2] ** 2) + d.qvel[2] ** 2) / 0.01)
            if self.jump_t == self.jump_steps + LAND_STEPS - 1 and self.air_steps == 0:
                rew["no_jump"] = -NO_JUMP_PENALTY                       # the jump never left the ground
            if self.jump_style == "natural":
                # look like a squat jump: torso level, no tumbling, both legs doing the same thing
                tilt = np.arccos(np.clip(up[2], -1.0, 1.0))
                rew["level"] = W["level"] * np.exp(-(tilt / 0.15) ** 2)
                rew["spin"] = W["spin"] * np.sum(self._sensor("imu_gyro")[:2] ** 2)
                q = d.qpos[7:]
                rew["symmetry"] = W["symmetry"] * ((q[0] + q[3]) ** 2 + (q[1] - q[4]) ** 2 + (q[2] - q[5]) ** 2)
        elif self.task in ("stand", "jump") or self.cmd[2] < 0.5:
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
    for task, terrain in (("stand", "flat"), ("walk", "flat"), ("walk", "stairs"), ("jump", "flat"), ("walk", "snow"), ("recover", "flat"), ("walk", "slope"), ("flip", "flat")):
        env = BipedEnv(task=task, terrain=terrain, height_scan=(terrain in ("stairs", "slope")))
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
