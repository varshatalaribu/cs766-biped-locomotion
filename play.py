"""
Run a trained policy.

  python play.py models/stand/best_model.zip --record videos/stand.mp4   # render an mp4 (works everywhere)
  mjpython play.py models/walk/best_model.zip --viewer                  # live 3D viewer (macOS needs mjpython)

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
import argparse, os, json, time
import numpy as np
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from biped_env import BipedEnv, DT, STAIR_X0, STEP_DEPTH, N_STEPS


def heading_deg(data):
    w, x, y, z = data.qpos[3:7]
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Recorder:
    """Offscreen video with a tracking 3/4 camera, a red arrow + label for each push, and a status line."""
    def __init__(self, env, width=960, height=720, azimuth=110.0, elevation=-12.0, distance=1.4):
        self.env = env
        self.r = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = env.torso
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        env.model.vis.headlight.ambient[:] = 0.35       # even lighting as the robot walks away from the lamps
        env.model.vis.headlight.diffuse[:] = 0.55
        self.frames, self.push_shown_until, self.push_vec = [], -1.0, np.zeros(3)
        from PIL import ImageFont
        try:
            self.font = ImageFont.load_default(size=max(18, height // 26))
        except TypeError:                       # Pillow < 10.1
            self.font = ImageFont.load_default()

    def _arrow(self, start, end, rgba, width=0.022):
        scn = self.r.scene
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(start, float), np.asarray(end, float))
        scn.ngeom += 1

    def capture(self, t, steps):
        env, d = self.env, self.env.data
        if env.push_left > 0:                   # a push is being applied right now
            self.push_vec = env.push_vec.copy()
            self.push_shown_until = t + 0.6     # keep it on screen long enough to see
        self.r.update_scene(d, camera=self.cam)
        pushing = t <= self.push_shown_until
        if pushing:
            c = d.xpos[env.torso] + np.array([0.045, 0.0, 0.05])    # middle of the torso box
            u = self.push_vec / (np.linalg.norm(self.push_vec) + 1e-9)
            L = 0.12 + 0.05 * np.linalg.norm(self.push_vec)           # longer arrow = stronger push
            self._arrow(c - u * (L + 0.09), c - u * 0.09, [0.95, 0.15, 0.1, 1.0])
        img = self.r.render()
        from PIL import Image, ImageDraw
        im = Image.fromarray(img); dr = ImageDraw.Draw(im)
        mode = "WALK  %.2f m/s" % env.cmd[0] if env.cmd[2] > 0.5 else "STAND"
        if env.cmd[2] > 0.5 and abs(env.cmd[1]) > 1e-3:
            mode += "  turn %+.2f rad/s" % env.cmd[1]
        status = "t = %5.1f s   %s   steps %d   heading %+4.0f deg" % (t, mode, steps, heading_deg(d))
        if env.stair_h > 0:
            status = "t = %5.1f s   %s   steps %d   on stair %d/%d (%.1f cm each)" % (
                t, mode, steps, round(env.ground() / env.stair_h), N_STEPS, env.stair_h * 100)
        dr.rectangle([0, 0, im.width, self.font.size + 16], fill=(0, 0, 0))
        dr.text((12, 8), status, fill=(255, 255, 255), font=self.font)
        if pushing:
            dr.text((12, self.font.size + 24), "PUSH %.1f N" % np.linalg.norm(self.push_vec),
                    fill=(235, 40, 30), font=self.font)
        dr.text((12, im.height - self.font.size - 12), "autonomous PPO controller - no manual input",
                fill=(230, 230, 230), font=self.font)
        self.frames.append(np.asarray(im))

    def save(self, path, fps):
        import imageio
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        imageio.mimsave(path, self.frames, fps=fps, quality=8, macro_block_size=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--record", default=None, help="output .mp4 path")
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--vx", type=float, default=None)
    p.add_argument("--yaw", type=float, default=None)
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--push-force", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--demo", action="store_true", help="walk model: stand 3 s, walk, stand 3 s")
    p.add_argument("--no-stop", action="store_true", help="with --demo: keep walking to the end (no final stand)")
    p.add_argument("--turn-demo", action="store_true", help="turn model: straight, left, straight, right")
    p.add_argument("--turn-rate", type=float, default=0.4, help="rad/s used by --turn-demo")
    p.add_argument("--stairs", type=float, default=None, help="step height in cm (adds a staircase ahead)")
    p.add_argument("--norm", default=None, help="vecnormalize .pkl to use (default: matching one next to the model)")
    a = p.parse_args()

    mdir = os.path.dirname(os.path.abspath(a.model))
    kw = json.load(open(os.path.join(mdir, "env_kwargs.json")))
    kw.update(randomize=False, obs_noise=0.0, max_steps=int(a.seconds / DT))
    if a.no_push: kw["push"] = False
    if a.push_force is not None: kw["push_force"] = (a.push_force, a.push_force)
    if a.stairs is not None:
        kw.update(terrain="stairs", stair_heights=(a.stairs / 100.0,), stair_start=(-0.2, -0.2))
    env = BipedEnv(**kw)
    # best_model.zip is saved with best_vecnormalize.pkl (its matching observation scaling)
    stem = os.path.splitext(os.path.basename(a.model))[0]
    cand = [a.norm, os.path.join(mdir, "best_vecnormalize.pkl") if stem == "best_model" else None,
            os.path.join(mdir, "vecnormalize.pkl")]
    norm_path = next(c for c in cand if c and os.path.exists(c))
    print("observation scaling:", os.path.basename(norm_path))
    norm = VecNormalize.load(norm_path, DummyVecEnv([lambda: BipedEnv(**kw)]))
    norm.training, norm.norm_reward = False, False
    model = PPO.load(a.model, device="cpu")

    obs, _ = env.reset(seed=a.seed)
    if env.task == "walk":
        vx = a.vx if a.vx is not None else 0.2
        yaw = a.yaw if a.yaw is not None else 0.0
        if a.turn_demo:
            # stand 2 s, then a fixed sequence of turn commands, all from one controller
            env.set_command(vx=0.0, yaw=0.0, gait_on=0)
            w, seg = a.turn_rate, lambda sec: int(sec / DT)
            T = [seg(2), seg(5), seg(11), seg(14), seg(20)]
            env.schedule = [(T[0], vx, 0.0, 1.0), (T[1], vx, +w, 1.0), (T[2], vx, 0.0, 1.0),
                            (T[3], vx, -w, 1.0), (T[4], vx, 0.0, 1.0)]
        elif a.demo:
            # stand 3 s -> walk -> stand the last 3 s, one controller, no manual intervention
            env.set_command(vx=0.0, yaw=0.0, gait_on=0)
            t_go, t_stop = int(3.0 / DT), kw["max_steps"] - int(3.0 / DT)
            env.schedule = [(t_go, vx, yaw, 1.0)] + ([] if a.no_stop else [(t_stop, 0.0, 0.0, 0.0)])
        else:
            env.set_command(vx=vx, yaw=yaw, gait_on=1)
            env.schedule = []
    contact_prev, steps_taken, fell = env._foot_state()[2], 0, False
    x0, y0, h0 = env.data.qpos[0], env.data.qpos[1], heading_deg(env.data)
    h_min = h_max = 0.0

    rec = Recorder(env) if a.record else None
    viewer = None
    if a.viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)

    for t in range(kw["max_steps"]):
        act, _ = model.predict(norm.normalize_obs(obs[None]), deterministic=True)
        obs, r, term, trunc, info = env.step(act[0])
        contact = env._foot_state()[2]
        steps_taken += int(np.sum((contact > 0.5) & (contact_prev < 0.5)))   # touchdowns
        contact_prev = contact
        dh = (heading_deg(env.data) - h0 + 180) % 360 - 180
        h_min, h_max = min(h_min, dh), max(h_max, dh)
        if rec is not None and t % 2 == 0:
            rec.capture((t + 1) * DT, steps_taken)
        if viewer is not None:
            viewer.sync(); time.sleep(DT)
            if not viewer.is_running(): break
        if term:
            fell = True
            break
        if trunc:
            break

    dist = np.hypot(env.data.qpos[0] - x0, env.data.qpos[1] - y0)
    print(f"time {(t+1)*DT:.1f} s | touchdowns (steps) {steps_taken} | distance {dist:.2f} m | "
          f"forward {env.data.qpos[0]-x0:+.2f} m | fell: {fell}")
    if env.stair_h > 0:
        top = env.data.qpos[0] > STAIR_X0 + N_STEPS * STEP_DEPTH + 0.1 and not fell
        print(f"stairs: {env.stair_h*100:.1f} cm steps | highest stair reached {round(env.ground()/env.stair_h)}/{N_STEPS} "
              f"| reached the top landing: {top}")
    print(f"heading change: most left {h_max:+.0f} deg, most right {h_min:+.0f} deg, "
          f"final {(heading_deg(env.data) - h0 + 180) % 360 - 180:+.0f} deg")
    if a.record:
        rec.save(a.record, fps=int(round(1 / (2 * DT))))
        print("wrote", a.record)
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
