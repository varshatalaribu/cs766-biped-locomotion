"""
Train a PPO policy for the HipV5 biped.

  python train.py --task stand                      # balance + push recovery (~15-30 min)
  python train.py --task walk                       # forward walking (a few hours)
  python train.py --task walk --resume models/walk/latest.zip   # continue a run
  python train.py --task walk --init models/stand/best_model.zip  # warm-start from another policy
  python train.py --task walk --name walk2 --resume models/walk/latest.zip --lr 1e-4 --steps 5e6   # fine-tune
  python train.py --task turn --init models/walk/latest.zip --keep-std --lr 1e-4   # turning (bonus)
  python train.py --task stairs --init models/walk/latest.zip --keep-std --lr 1e-4  # stair climbing (bonus)
  python train.py --task stairs --name stairs2 --init models/stairs/latest.zip --keep-std --lr 5e-5  # more stairs training

Outputs (per run name, default = task):
  models/<name>/latest.zip + vecnormalize.pkl, best_model.zip + best_vecnormalize.pkl, checkpoints/
  runs/<name>/  TensorBoard logs  ->  tensorboard --logdir runs
"""
import argparse, os, json, pickle, multiprocessing as mp
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList, BaseCallback
from biped_env import BipedEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def env_kwargs(task):
    if task == "stand":
        return dict(task="stand", push=True, push_force=(1.0, 3.0), randomize=True)
    if task == "turn":   # walking + turn-rate command (left/right, up to 0.4 rad/s); 25% of commands are straight
        return dict(task="walk", cmd_vx=(0.10, 0.25), cmd_yaw=(-0.4, 0.4), yaw_zero_prob=0.25,
                    push=True, push_force=(0.5, 2.0), randomize=True)
    if task == "stairs":  # walking onto a staircase with a height scan; step height picked per episode
        # weighted toward the hard heights (2-3 cm); a third of starts are partway up the stairs; most episodes
        # practise standing -> walking (mode_probs: 35% walk all episode, 5% stand all episode, 60% stand -> walk)
        return dict(task="walk", terrain="stairs", stair_heights=(0.0, 0.015, 0.02, 0.02, 0.025, 0.025, 0.03, 0.03),
                    stair_start=(-0.5, 1.3), mode_probs=(0.35, 0.05),
                    height_scan=True, cmd_vx=(0.15, 0.25), push=True, push_force=(0.5, 1.5), randomize=True)
    return dict(task="walk", cmd_vx=(0.10, 0.30), push=True, push_force=(0.5, 2.0), randomize=True)


class SaveBestVecNormalize(BaseCallback):
    """Called by EvalCallback on a new best model: save the observation scaling that goes with it."""
    def __init__(self, path):
        super().__init__(); self.path = path
    def _on_step(self):
        self.model.get_vec_normalize_env().save(self.path)
        return True


class SaveVecNormalize(BaseCallback):
    """Keep vecnormalize.pkl next to the checkpoints so play.py can load it."""
    def __init__(self, path, every):
        super().__init__(); self.path, self.every = path, every
    def _on_step(self):
        if self.n_calls % self.every == 0:
            self.model.get_vec_normalize_env().save(self.path)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["stand", "walk", "turn", "stairs"], default="stand")
    p.add_argument("--name", default=None, help="run name (default: task)")
    p.add_argument("--steps", type=float, default=None,
                   help="total env steps (default: 3e6 stand, 2e7 walk, 1e7 turn/stairs)")
    p.add_argument("--n-envs", type=int, default=max(1, min(16, mp.cpu_count() - 1)))
    p.add_argument("--resume", default=None, help="continue training this .zip (keeps its normalizer)")
    p.add_argument("--init", default=None, help="warm-start weights from this .zip")
    p.add_argument("--keep-std", action="store_true",
                   help="with --init: keep the source policy's exploration noise (good when fine-tuning a related skill)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4, help="learning rate (use ~1e-4 when fine-tuning)")
    p.add_argument("--target-kl", type=float, default=0.03,
                   help="stop each update early if the policy moves too far (keeps training stable)")
    a = p.parse_args()

    name = a.name or a.task
    steps = int(a.steps or {"stand": 3e6, "walk": 2e7, "turn": 1e7, "stairs": 1e7}[a.task])
    mdir, ldir = os.path.join(HERE, "models", name), os.path.join(HERE, "runs")
    os.makedirs(mdir, exist_ok=True)
    kw = env_kwargs(a.task)
    json.dump(kw, open(os.path.join(mdir, "env_kwargs.json"), "w"), indent=2)

    vec_cls = SubprocVecEnv if a.n_envs > 1 else DummyVecEnv
    venv = make_vec_env(BipedEnv, n_envs=a.n_envs, seed=a.seed, env_kwargs=kw, vec_env_cls=vec_cls)
    vn_path = os.path.join(mdir, "vecnormalize.pkl")
    src = a.resume or a.init
    src_vn = None
    if src:   # the observation scaling saved with that model (best_model.zip -> best_vecnormalize.pkl)
        cands = [os.path.join(os.path.dirname(src), "best_vecnormalize.pkl")] if os.path.basename(src) == "best_model.zip" else []
        src_vn = next((c for c in cands + [os.path.join(os.path.dirname(src), "vecnormalize.pkl")] if os.path.exists(c)), None)
    if src_vn:
        with open(src_vn, "rb") as f:
            old = pickle.load(f)
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=old.clip_obs, gamma=old.gamma)
        n_old = old.obs_rms.mean.shape[0]
        venv.obs_rms.mean[:n_old], venv.obs_rms.var[:n_old] = old.obs_rms.mean, old.obs_rms.var
        venv.obs_rms.count, venv.ret_rms = old.obs_rms.count, old.ret_rms
        n_extra = venv.obs_rms.mean.shape[0] - n_old
        if n_extra > 0:          # new inputs (height scan): statistics over terrain positions and step heights
            probe = BipedEnv(**{**kw, "push": False}); sc = []
            for h in probe.stair_heights:
                probe.stair_h = h
                sc += [probe.scan(x) for x in np.linspace(-0.6, 2.6, 400)]
            sc = np.array(sc)
            venv.obs_rms.mean[n_old:], venv.obs_rms.var[n_old:] = sc.mean(0), np.maximum(sc.var(0), 1e-2)
            print(f"warm start: {n_extra} new input dims (height scan) added")
        venv.training = True
        if a.init:
            # Warm start on a different task: inputs that never varied in the source run (gait clock,
            # command) have ~zero variance and would be blown up to +-10. Reset them to neutral stats,
            # and reset the reward normalizer since the reward is different.
            rms = venv.obs_rms
            # Inputs whose spread is much wider in the new task (e.g. a turn command that was always 0)
            # get the new task's statistics; the rest keep the source policy's scaling.
            probe = BipedEnv(**{**kw, "push": False})
            obs_s = []
            for i in range(200):
                o, _ = probe.reset(seed=10_000 + i)
                obs_s.append(o)
                for t in range(1, 400, 7):                   # sample commands that change mid-episode
                    while probe.schedule and probe.schedule[0][0] <= t:
                        _, vx, yaw, g = probe.schedule.pop(0); probe.cmd[:] = [vx, yaw, g]
                    obs_s.append(np.concatenate([o[:31], probe.cmd, o[34:]]).astype(np.float32))
            obs_s = np.array(obs_s)
            new_mean, new_var = obs_s.mean(0), obs_s.var(0)
            changed = (rms.var < 1e-4) | (new_var > 10 * rms.var + 1e-6)
            changed[:31] &= rms.var[:31] < 1e-4              # only the command/clock block may be re-scaled
            changed[37:] = False                             # height-scan stats were set above
            rms.mean[changed] = new_mean[changed]
            rms.var[changed] = np.maximum(new_var[changed], 1e-2)
            if not a.keep_std:   # a new skill: let the input statistics adapt quickly to it
                rms.count = min(rms.count, 1e4)
            # (fine-tuning keeps the long statistics memory, so early falls on the new terrain can't
            #  suddenly re-scale the inputs the pretrained network relies on)
            if not a.keep_std:   # a new skill: the reward scale is different, so relearn it
                venv.ret_rms.mean, venv.ret_rms.var, venv.ret_rms.count = 0.0, 1.0, 1e-4
            # (fine-tuning a related skill keeps the reward scale, so the value estimates stay valid)
            print(f"warm start: re-scaled {int(changed.sum())} input dims {list(np.flatnonzero(changed))}")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    eval_env = VecNormalize(make_vec_env(BipedEnv, n_envs=1, seed=a.seed + 1000,
                                         env_kwargs={**kw, "obs_noise": 0.0}),
                            norm_obs=True, norm_reward=False, training=False)
    eval_env.obs_rms = venv.obs_rms   # share the running statistics

    if a.resume:
        model = PPO.load(a.resume, env=venv, tensorboard_log=ldir, device="cpu",
                         custom_objects=dict(learning_rate=a.lr, lr_schedule=lambda _: a.lr, target_kl=a.target_kl))
    else:
        n_steps = 512 if a.n_envs >= 4 else 2048
        model = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=max(64, n_steps * a.n_envs // 4),
                    n_epochs=5, learning_rate=a.lr, target_kl=a.target_kl, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.0, vf_coef=0.5, max_grad_norm=1.0,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-2.0),
                    tensorboard_log=ldir, seed=a.seed, verbose=1, device="cpu")
        if a.init:
            src_params = PPO.load(a.init, device="cpu").get_parameters()
            if not a.keep_std:
                src_params["policy"].pop("log_std", None)   # fresh exploration noise for a new task
            # extra inputs (height scan): first-layer weights for them start at zero, so the warm-started
            # network behaves exactly like the source policy until training learns to use the new inputs
            new_sd = model.policy.state_dict(); padded = False
            for k, w in src_params["policy"].items():
                if k in new_sd and w.shape != new_sd[k].shape and w.dim() == 2 and w.shape[0] == new_sd[k].shape[0]:
                    pad = new_sd[k].clone().zero_(); pad[:, :w.shape[1]] = w
                    src_params["policy"][k] = pad; padded = True
            if padded:
                src_params.pop("policy.optimizer", None)    # Adam state has the old shapes
            model.set_parameters(src_params, exact_match=False)

    every = max(50_000 // a.n_envs, 1)
    cbs = CallbackList([
        CheckpointCallback(every * 4, os.path.join(mdir, "checkpoints"), name_prefix=name),
        EvalCallback(eval_env, best_model_save_path=mdir, eval_freq=every, n_eval_episodes=10,
                     deterministic=True, verbose=1,
                     callback_on_new_best=SaveBestVecNormalize(os.path.join(mdir, "best_vecnormalize.pkl"))),
        SaveVecNormalize(vn_path, every),
    ])
    try:
        model.learn(total_timesteps=steps, callback=cbs, tb_log_name=name,
                    reset_num_timesteps=not a.resume, progress_bar=False)
    finally:
        model.save(os.path.join(mdir, "latest"))
        venv.save(vn_path)
        print(f"saved {mdir}/latest.zip and vecnormalize.pkl")


if __name__ == "__main__":
    main()
