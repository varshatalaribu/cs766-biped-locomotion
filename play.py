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
  --stairs 2          put a staircase ahead with 2 cm steps (use with --demo --no-stop for the stairs video)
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

from biped_env import BipedEnv, DT, N_STEPS, STAIR_X0, STEP_DEPTH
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
        if env.cmd[2] > 0.5 and abs(env.cmd[1]) > 1e-3:
            mode += "  turn %+.2f rad/s" % env.cmd[1]
        if env.stair_h > 0:
            return "t = %5.1f s   %s   steps %d   on stair %d/%d (%.1f cm each)" % (
                t, mode, steps, round(env.ground() / env.stair_h), N_STEPS, env.stair_h * 100)
        return "t = %5.1f s   %s   steps %d   heading %+4.0f deg" % (t, mode, steps, heading_deg(env.data))

    def capture(self, t, steps):
        """Render one video frame at time t: the robot, a push arrow if a push is on, and the text overlays."""
        from PIL import Image, ImageDraw
        env, d = self.env, self.env.data
        if env.push_left > 0:                   # a push is being applied right now
            self.push_vec = env.push_vec.copy()
            self.push_shown_until = t + 0.6     # keep it on screen long enough to see
        pushing = t <= self.push_shown_until

        self.r.update_scene(d, camera=self.cam)
        if pushing:                             # arrow pointing at the middle of the torso box
            c = d.xpos[env.torso] + np.array([0.045, 0.0, 0.05])
            u = self.push_vec / (np.linalg.norm(self.push_vec) + 1e-9)
            L = 0.12 + 0.05 * np.linalg.norm(self.push_vec)           # longer arrow = stronger push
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
                fill=(230, 230, 230), font=self.font)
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
    rec = Recorder(env) if a.record else None
    viewer = None
    if a.viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)

    for t in range(env.max_steps):
        obs, _, fell, truncated, _ = env.step(policy(obs))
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
    if env.stair_h > 0:
        top = d.qpos[0] > STAIR_X0 + N_STEPS * STEP_DEPTH + 0.1 and not fell   # 10 cm onto the top landing
        print(f"stairs: {env.stair_h * 100:.1f} cm steps | highest stair reached {round(env.ground() / env.stair_h)}/{N_STEPS} "
              f"| reached the top landing: {top}")
    print(f"heading change: most left {turn_max:+.0f} deg, most right {turn_min:+.0f} deg, "
          f"final {wrap_deg(heading_deg(d) - h0):+.0f} deg")
    if rec is not None:
        rec.save(a.record, fps=int(round(1 / (2 * DT))))
        print("wrote", a.record)
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
