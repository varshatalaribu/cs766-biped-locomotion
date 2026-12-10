"""
Run a trained policy.

This file is Stage 4 of the pipeline: it loads a trained controller, runs it in the environment it was trained
in (without randomization or sensor noise), prints what the robot did, and optionally records a video or opens
a live 3D viewer.

  python play.py models/stand/best_model.zip --record videos/stand.mp4   # render an mp4 (works everywhere)
  mjpython play.py models/walk/latest.zip --viewer                      # live 3D viewer (macOS needs mjpython)

Options
  --seconds 20        episode length
  --vx 0.2            forward speed command (walk)
  --yaw 0.0           turn-rate command, rad/s (walk)
  --no-push           disable random pushes
  --push-force 2.0    push strength for the demo
  --demo              (walk model) stand 3 s -> walk -> stand 3 s with one controller, for the video
  --no-stop           with --demo: keep walking to the end
  --turn-demo         (turn model) stand 2 s -> straight -> turn left -> straight -> turn right -> straight
  (recover model)     stand, get shoved over at 2 s, get up; shoved again 3 s after each get-up (--shove N)
  --stairs 2          put a staircase ahead with 2 cm steps (use with --demo --no-stop for the stairs video)
  --slope 8           walk over a hill with 8 deg ramps (use with --demo --no-stop; stairs/slope models)
  --snow 0.3          walk on snow with foot-floor friction 0.3 (normal floor: 1.0; icy snow: ~0.2)
  --jump-demo         (jump model) stand 2 s, then jump every 3 s, with no pushes
The script prints steps taken, distance and whether the robot fell, which is what the video must show.
"""
import argparse
import json
import os
import time

import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from biped_env import BipedEnv, DT, N_STEPS, STAIR_X0, STEP_DEPTH, FALL_UP, FALL_HEIGHT, SLOPE_X0, RAMP_LEN, TOP_LEN
from train import normalizer_path


def heading_deg(data):
    """Torso yaw angle (which way it faces, seen from above), degrees, from the orientation quaternion."""
    w, x, y, z = data.qpos[3:7]
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def wrap_deg(a):
    """Wrap an angle to [-180, 180) degrees, so e.g. a turn from 170 to -170 counts as +20, not -340."""
    return (a + 180) % 360 - 180


class Recorder:
    """Offscreen video with a tracking 3/4 camera, a red arrow + label for each push, and a status line."""
    def __init__(self, env, width=960, height=720, azimuth=110.0, elevation=-12.0, distance=1.4):
        """Set up an offscreen renderer and a camera that follows the torso from the front-left."""
        from PIL import ImageFont
        self.env = env
        self.r = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = env.torso
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        env.model.vis.headlight.ambient[:] = 0.35       # even lighting as the robot walks away from the lamps
        env.model.vis.headlight.diffuse[:] = 0.55
        self.frames, self.push_shown_until, self.push_vec = [], -1.0, np.zeros(3)
        self.jumps = 0                                  # jumps started so far (shown in the jump demo)
        self.falls = self.getups = 0                    # recover demo counters
        self.standing = True
        try:
            self.font = ImageFont.load_default(size=max(18, height // 26))
        except TypeError:                               # Pillow < 10.1
            self.font = ImageFont.load_default()

    def _arrow(self, start, end, rgba, width=0.022):
        """Add a 3D arrow from `start` to `end` (world coordinates) to the scene about to be rendered."""
        scn = self.r.scene
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(start, float), np.asarray(end, float))
        scn.ngeom += 1

    def _status(self, t, steps):
        """The status line at the top of the video: time, mode, steps taken, and heading or stair number."""
        env = self.env
        mode = "WALK  %.2f m/s" % env.cmd[0] if env.cmd[2] > 0.5 else "STAND"
        if env.task == "flip":
            up = env._sensor("torso_up")[2]
            return "t = %5.1f s   %s   turned %3.0f deg of 360   torso %.0f cm" % (
                t, "AIRBORNE" if env.airborne() else "ON THE GROUND", env.flip_rot, 100 * env.data.qpos[2])
        if env.task == "recover":
            up = env._sensor("torso_up")[2]
            stood = up > 0.9 and env.data.qpos[2] > 0.38
            return "t = %5.1f s   %s   torso %.0f cm   upright %.0f%%" % (
                t, "STANDING" if stood else "GETTING UP", 100 * env.data.qpos[2], 100 * max(0.0, up))
        if env.task == "jump":
            mode = ("IN THE AIR" if env.airborne() else "JUMP") if 0 <= env.jump_t < env.jump_steps + 10 else "STAND"
            return "t = %5.1f s   %s   jumps %d   torso %.1f cm above stand" % (
                t, mode, self.jumps, 100 * max(0.0, env.data.qpos[2] - 0.436))
        if env.cmd[2] > 0.5 and abs(env.cmd[1]) > 1e-3:
            mode += "  turn %+.2f rad/s" % env.cmd[1]
        if env.stair_h > 0:
            return "t = %5.1f s   %s   steps %d   on stair %d/%d (%.1f cm each)" % (
                t, mode, steps, round(env.ground() / env.stair_h), N_STEPS, env.stair_h * 100)
        if env.slope_deg > 0:
            x, g = env.data.qpos[0], env.ground()
            where = "before the hill" if x < SLOPE_X0 else "UPHILL" if x < SLOPE_X0 + RAMP_LEN else \
                "on top" if x < SLOPE_X0 + RAMP_LEN + TOP_LEN else "DOWNHILL" if x < SLOPE_X0 + 2 * RAMP_LEN + TOP_LEN \
                else "past the hill"
            return "t = %5.1f s   %s   steps %d   hill %.0f deg: %s (%.0f cm up)" % (
                t, mode, steps, env.slope_deg, where, 100 * g)
        if env.snow_mu is not None:
            return "t = %5.1f s   %s   steps %d   SNOW (friction %.2f)" % (t, mode, steps, env.snow_mu)
        return "t = %5.1f s   %s   steps %d   heading %+4.0f deg" % (t, mode, steps, heading_deg(env.data))

    def capture(self, t, steps):
        """Render one video frame at time t: the robot, a push arrow if a push is on, and the text overlays."""
        from PIL import Image, ImageDraw
        env, d = self.env, self.env.data
        if env.push_left > 0:                   # a push is being applied right now
            self.push_vec = env.push_vec.copy()
            self.push_shown_until = t + 0.6     # keep it on screen long enough to see
        if env.shove is not None and env.shove[0] <= env.steps < env.shove[1]:   # recover demo: the shove
            self.push_vec = env.shove[2].copy()
            self.push_shown_until = t + 0.6
        pushing = t <= self.push_shown_until

        self.r.update_scene(d, camera=self.cam)
        if pushing:                             # arrow pointing at the middle of the torso box
            c = d.xpos[env.torso] + np.array([0.045, 0.0, 0.05])
            u = self.push_vec / (np.linalg.norm(self.push_vec) + 1e-9)
            L = 0.12 + 0.05 * min(np.linalg.norm(self.push_vec), 6.0)   # longer arrow = stronger push (capped)
            self._arrow(c - u * (L + 0.09), c - u * 0.09, [0.95, 0.15, 0.1, 1.0])
        im = Image.fromarray(self.r.render())

        # 2D text overlays drawn with Pillow on top of the rendered image
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, self.font.size + 16], fill=(0, 0, 0))
        dr.text((12, 8), self._status(t, steps), fill=(255, 255, 255), font=self.font)
        if pushing:
            dr.text((12, self.font.size + 24), "PUSH %.1f N" % np.linalg.norm(self.push_vec),
                    fill=(235, 40, 30), font=self.font)
        dr.text((12, im.height - self.font.size - 12), "autonomous PPO controller - no manual input",
                fill=(230, 230, 230), font=self.font, stroke_width=2, stroke_fill=(0, 0, 0))   # outlined: readable on snow
        self.frames.append(np.asarray(im))

    def save(self, path, fps):
        """Write the captured frames to an mp4 file (needs imageio-ffmpeg)."""
        import imageio
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        imageio.mimsave(path, self.frames, fps=fps, quality=8, macro_block_size=8)


def parse_args():
    """Command-line options (python play.py --help lists them with this file's docstring)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--record", default=None, help="output .mp4 path")
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--vx", type=float, default=0.2)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--push-force", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--demo", action="store_true", help="walk model: stand 3 s, walk, stand 3 s")
    p.add_argument("--no-stop", action="store_true", help="with --demo: keep walking to the end (no final stand)")
    p.add_argument("--turn-demo", action="store_true", help="turn model: straight, left, straight, right")
    p.add_argument("--turn-rate", type=float, default=0.4, help="rad/s used by --turn-demo")
    p.add_argument("--stairs", type=float, default=None, help="step height in cm (adds a staircase ahead)")
    p.add_argument("--shove", type=float, default=25.0, help="recover model: shove force, N (default 25)")
    p.add_argument("--slope", type=float, default=None, help="hill ramp angle in degrees (adds a hill ahead)")
    p.add_argument("--snow", type=float, default=None, help="snow floor with this foot-floor friction (e.g. 0.3)")
    p.add_argument("--jump-demo", action="store_true", help="jump model: stand 2 s, then jump every 3 s")
    p.add_argument("--norm", default=None, help="vecnormalize .pkl to use (default: the one saved with the model)")
    return p.parse_args()


def make_env(a):
    """The training environment of this model (env_kwargs.json), without randomization or sensor noise."""
    with open(os.path.join(os.path.dirname(os.path.abspath(a.model)), "env_kwargs.json")) as f:
        kw = json.load(f)
    kw.update(randomize=False, obs_noise=0.0, max_steps=int(a.seconds / DT))
    if a.no_push:
        kw["push"] = False
    if a.push_force is not None:
        kw["push_force"] = (a.push_force, a.push_force)
    if a.slope is not None:    # one hill of the requested angle, robot starting 0.8 m before it
        kw.update(terrain="slope", slope_angles=(a.slope,), stair_start=(-0.2, -0.2), height_scan=True)
    if a.snow is not None:     # snow floor with one friction value
        kw.update(terrain="snow", snow_friction=(a.snow,))
    if a.stairs is not None:   # one staircase of the requested height, robot starting 0.8 m before it
        kw.update(terrain="stairs", stair_heights=(a.stairs / 100.0,), stair_start=(-0.2, -0.2))
    return BipedEnv(**kw)


def load_policy(a, env):
    """Returns policy(obs) -> action: the PPO network with the observation scaling it was trained with.
    deterministic=True uses the network's mean action, without the exploration noise used in training."""
    norm_path = a.norm or normalizer_path(a.model)
    if norm_path is None:
        raise FileNotFoundError(f"no vecnormalize .pkl next to {a.model}; pass one with --norm")
    print("observation scaling:", os.path.basename(norm_path))
    norm = VecNormalize.load(norm_path, DummyVecEnv([lambda: env]))
    norm.training, norm.norm_reward = False, False   # use the saved statistics as they are
    model = PPO.load(a.model, device="cpu")
    return lambda obs: model.predict(norm.normalize_obs(obs[None]), deterministic=True)[0][0]


def set_commands(env, a):
    """Replace the random command plan from reset() with the one asked for on the command line.
    env.schedule holds (step, vx, yaw, gait_on) changes that the environment applies at those steps."""
    if env.task == "jump":   # jump at 2 s and then every 3 s (or one jump at 2 s without --jump-demo)
        gap = 3.0 if a.jump_demo else 1e9
        env.jump_queue = [int((2.0 + gap * i) / DT) for i in range(50) if 2.0 + gap * i < a.seconds - 1.5]
        return
    if env.task == "recover":   # the episode already starts lying face down: the demo is the get-up itself
        return
    if env.task != "walk":
        return
    T = lambda sec: int(sec / DT)                      # seconds -> policy steps
    if a.turn_demo:   # stand 2 s, then straight, left, straight, right, straight
        w = a.turn_rate
        env.set_command(vx=0.0, yaw=0.0, gait_on=0)
        env.schedule = [(T(2), a.vx, 0.0, 1.0), (T(5), a.vx, +w, 1.0), (T(11), a.vx, 0.0, 1.0),
                        (T(14), a.vx, -w, 1.0), (T(20), a.vx, 0.0, 1.0)]
    elif a.demo:      # stand 3 s, walk, and stand again for the last 3 s (unless --no-stop)
        env.set_command(vx=0.0, yaw=0.0, gait_on=0)
        env.schedule = [(T(3), a.vx, a.yaw, 1.0)]
        if not a.no_stop:
            env.schedule.append((env.max_steps - T(3), 0.0, 0.0, 0.0))
    else:             # walk from the start
        env.set_command(vx=a.vx, yaw=a.yaw, gait_on=1)
        env.schedule = []


def main():
    """Run one episode with the trained policy, then print the results (and save the video if asked)."""
    a = parse_args()
    env = make_env(a)
    policy = load_policy(a, env)

    env.reset(seed=a.seed)
    set_commands(env, a)
    obs = env._obs()                                   # observation with the new command

    # bookkeeping for the printed results
    contact_prev, touchdowns, fell = env._foot_state()[2], 0, False
    x0, y0, h0 = env.data.qpos[0], env.data.qpos[1], heading_deg(env.data)
    turn_min = turn_max = 0.0
    jumps = []                                         # per jump: [longest flight, steps; max rise, m; current flight]
    rec = Recorder(env) if a.record else None
    viewer = None
    if a.viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)

    falls = getups = 0
    standing, up_for, down = True, 0, False
    for t in range(env.max_steps):
        jumping_before = env.jump_t >= 0
        obs, _, fell, truncated, _ = env.step(policy(obs))
        if env.task == "recover":
            up_z, z = env._sensor("torso_up")[2], env.data.qpos[2]
            if not down and (up_z < FALL_UP or z < FALL_HEIGHT):
                down, standing, falls = True, False, falls + 1           # it fell
            up_for = up_for + 1 if (up_z > 0.9 and z > 0.38) else 0
            if down and up_for >= int(1.0 / DT):                          # standing again for 1 s: it got up
                down, standing, getups = False, True, getups + 1
            if rec is not None:
                rec.falls, rec.getups, rec.standing = falls, getups, standing
        if env.task == "jump" and env.jump_t >= 0:
            if not jumping_before or env.jump_t == 0:
                jumps.append([0, 0.0, 0])
                if rec is not None:
                    rec.jumps = len(jumps)
            jumps[-1][2] = jumps[-1][2] + 1 if env.airborne() else 0      # length of the current flight
            jumps[-1][0] = max(jumps[-1][0], jumps[-1][2])
            jumps[-1][1] = max(jumps[-1][1], env.data.qpos[2] - 0.436)
        contact = env._foot_state()[2]
        touchdowns += int(np.sum((contact > 0.5) & (contact_prev < 0.5)))   # a foot that just landed = 1 step
        contact_prev = contact
        turn = wrap_deg(heading_deg(env.data) - h0)
        turn_min, turn_max = min(turn_min, turn), max(turn_max, turn)
        if rec is not None and t % 2 == 0:             # video at 25 fps
            rec.capture((t + 1) * DT, touchdowns)
        if viewer is not None:                         # live viewer: show the new state at real-time speed
            viewer.sync()
            time.sleep(DT)
            if not viewer.is_running():
                break
        if fell or truncated:
            break

    d = env.data
    print(f"time {(t + 1) * DT:.1f} s | touchdowns (steps) {touchdowns} | distance {np.hypot(d.qpos[0] - x0, d.qpos[1] - y0):.2f} m | "
          f"forward {d.qpos[0] - x0:+.2f} m | fell: {fell}")
    if env.slope_deg > 0:
        end = SLOPE_X0 + 2 * RAMP_LEN + TOP_LEN
        print(f"hill: {env.slope_deg:.0f} deg ramps | reached the top: {d.qpos[0] > SLOPE_X0 + RAMP_LEN + 0.1} | "
              f"over the hill and back on the flat: {d.qpos[0] > end + 0.1 and not fell}")
    if env.stair_h > 0:
        top = d.qpos[0] > STAIR_X0 + N_STEPS * STEP_DEPTH + 0.1 and not fell   # 10 cm onto the top landing
        print(f"stairs: {env.stair_h * 100:.1f} cm steps | highest stair reached {round(env.ground() / env.stair_h)}/{N_STEPS} "
              f"| reached the top landing: {top}")
    if env.task == "flip":
        up = env._sensor("torso_up")[2]
        print(f"turned {env.flip_rot:.0f} deg of 360 | landed on its feet: "
              f"{up > 0.9 and d.qpos[2] > 0.38} | torso {100*d.qpos[2]:.0f} cm")
    if env.task == "recover":
        up = env._sensor("torso_up")[2]
        print(f"got up and stood: {up > 0.9 and d.qpos[2] > 0.38} | torso {100*d.qpos[2]:.0f} cm | "
              f"lean {np.degrees(np.arccos(min(1.0, max(-1.0, up)))):.0f} deg")
    if env.task == "jump":
        for i, (air, rise, _) in enumerate(jumps):
            print(f"jump {i + 1}: longest time fully off the ground {air * DT * 1000:.0f} ms, torso rose {rise * 100:.1f} cm")
        print(f"jumps: {len(jumps)} | landed and kept standing: {not fell}")
    print(f"heading change: most left {turn_max:+.0f} deg, most right {turn_min:+.0f} deg, "
          f"final {wrap_deg(heading_deg(d) - h0):+.0f} deg")
    if rec is not None:
        rec.save(a.record, fps=int(round(1 / (2 * DT))))
        print("wrote", a.record)
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
