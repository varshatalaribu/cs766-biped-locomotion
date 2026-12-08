"""
Train a PPO policy for the HipV5 biped.

This file is Stage 3 of the pipeline. It runs many copies of BipedEnv (biped_env.py) in parallel, normalizes
their observations and rewards, and trains a neural-network controller with PPO (Proximal Policy Optimization,
from Stable-Baselines3). Skills are trained in order, each starting from the previous one:
stand -> walk -> turn, and walk -> stairs -> stairs2.

  python train.py --task stand                      # balance + push recovery (~15-30 min)
  python train.py --task walk --init models/stand/best_model.zip   # forward walking, warm start (a few hours)
  python train.py --task walk --resume models/walk/latest.zip      # continue a run
  python train.py --task walk --name walk2 --resume models/walk/latest.zip --lr 1e-4 --steps 5e6   # fine-tune
  python train.py --task turn --init models/walk/latest.zip --keep-std --lr 1e-4    # turning (bonus)
  python train.py --task stairs --init models/walk/latest.zip --keep-std --lr 1e-4  # stair climbing (bonus)
  python train.py --task stairs --name stairs3 --init models/stairs2/best_model.zip --keep-std --lr 5e-5  # more stairs

--resume  continues the same run: same weights, optimizer, normalizer, learning rate and environment settings
          (env_kwargs.json next to the model). Pass --lr to change the learning rate.
--init    starts a new run on --task from another policy's weights (warm start).

Outputs (per run name, default = task):
  models/<name>/latest.zip + vecnormalize.pkl, best_model.zip + best_vecnormalize.pkl, checkpoints/, env_kwargs.json
  runs/<name>_*/  TensorBoard logs  ->  tensorboard --logdir runs

A policy (.zip) only works together with the observation scaling it was trained with (vecnormalize .pkl):
the network was trained on normalized inputs, so play.py and warm starts always load the two as a pair.
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from biped_env import BipedEnv, OBS, OBS_BASE

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LR, DEFAULT_TARGET_KL = 3e-4, 0.03

# Environment settings (BipedEnv keyword arguments) and default training length (env steps) for each task.
# "turn" and "stairs" are the walk task with different settings.
TASKS = {
    "stand": (dict(task="stand", push=True, push_force=(1.0, 3.0), randomize=True), 3e6),
    "walk": (dict(task="walk", cmd_vx=(0.10, 0.30), push=True, push_force=(0.5, 2.0), randomize=True), 2e7),
    # walking + turn-rate command (left/right, up to 0.4 rad/s); 25% of commands are straight
    "turn": (dict(task="walk", cmd_vx=(0.10, 0.25), cmd_yaw=(-0.4, 0.4), yaw_zero_prob=0.25,
                  push=True, push_force=(0.5, 2.0), randomize=True), 1e7),
    # walking onto a staircase with a height scan, step height drawn per episode, weighted toward the hard
    # heights (2-3 cm); a third of starts are partway up; most episodes practise standing -> walking
    # (mode_probs: 35% walk the whole episode, 5% stand the whole episode, 60% stand -> walk)
    "stairs": (dict(task="walk", terrain="stairs",
                    stair_heights=(0.0, 0.015, 0.02, 0.02, 0.025, 0.025, 0.03, 0.03),
                    stair_start=(-0.5, 1.3), mode_probs=(0.35, 0.05), height_scan=True,
                    cmd_vx=(0.15, 0.25), push=True, push_force=(0.5, 1.5), randomize=True), 1e7),
}


def normalizer_path(model_path):
    """The observation-scaling file saved with a model: best_model.zip -> best_vecnormalize.pkl,
    anything else -> vecnormalize.pkl. Warns if the matching file is missing and another one is used.
    Returns None if there is no scaling file at all. (Also used by play.py.)"""
    folder = os.path.dirname(os.path.abspath(model_path))
    is_best = os.path.splitext(os.path.basename(model_path))[0] == "best_model"
    wanted = os.path.join(folder, "best_vecnormalize.pkl" if is_best else "vecnormalize.pkl")
    if os.path.exists(wanted):
        return wanted
    fallback = os.path.join(folder, "vecnormalize.pkl")
    if is_best and os.path.exists(fallback):
        print(f"WARNING: {wanted} not found; using {fallback} (saved with latest.zip, not with best_model.zip)")
        return fallback
    return None


# ============================================================================ callbacks
# Callbacks are hooks that Stable-Baselines3 calls during model.learn(); here they save files.

class SaveVecNormalize(BaseCallback):
    """Save the observation scaling. With every=None it saves each time it is called (EvalCallback calls it on a
    new best model); otherwise every `every` steps, next to the checkpoints."""
    def __init__(self, path, every=None):
        super().__init__()
        self.path, self.every = path, every

    def _on_step(self):
        """Called by Stable-Baselines3; returning True means "keep training"."""
        if self.every is None or self.n_calls % self.every == 0:
            self.model.get_vec_normalize_env().save(self.path)
        return True


def make_callbacks(name, mdir, eval_env, n_envs):
    """The three things saved during training:
      checkpoints/<name>_<steps>_steps.zip   every ~200k env steps (a history to go back to)
      best_model.zip + best_vecnormalize.pkl whenever 10 evaluation episodes beat the best mean reward so far
      vecnormalize.pkl                       every ~50k env steps (the scaling that goes with latest.zip)"""
    every = max(50_000 // n_envs, 1)          # callbacks count calls, one per vectorized step: ~50k env steps
    return CallbackList([
        CheckpointCallback(every * 4, os.path.join(mdir, "checkpoints"), name_prefix=name),
        EvalCallback(eval_env, best_model_save_path=mdir, eval_freq=every, n_eval_episodes=10,
                     deterministic=True, verbose=1,
                     callback_on_new_best=SaveVecNormalize(os.path.join(mdir, "best_vecnormalize.pkl"))),
        SaveVecNormalize(os.path.join(mdir, "vecnormalize.pkl"), every),
    ])


# ============================================================================ observation normalization
# VecNormalize keeps a running mean and variance of every observation input and feeds the network
# (obs - mean) / sqrt(var), clipped to +-10. It also divides rewards by a running estimate of the return's
# spread, which keeps PPO's value targets in a similar range for every task.

def copy_normalizer(venv, old):
    """Wrap venv in a VecNormalize that starts from the saved statistics `old`. If the new task has extra
    inputs (height scan), they are appended after the old ones and given statistics of their own.
    Returns (normalized env, number of extra inputs)."""
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=old.clip_obs, gamma=old.gamma)
    n_old, n_new = old.obs_rms.mean.shape[0], venv.obs_rms.mean.shape[0]
    if n_old > n_new:
        raise ValueError(f"the source policy has {n_old} inputs but this task has only {n_new}")
    venv.obs_rms.mean[:n_old], venv.obs_rms.var[:n_old] = old.obs_rms.mean, old.obs_rms.var
    venv.obs_rms.count, venv.ret_rms = old.obs_rms.count, old.ret_rms
    venv.training = True                      # keep updating the statistics while training
    return venv, n_new - n_old


def height_scan_stats(venv, kw, n_old):
    """Statistics for new height-scan inputs: scan values over all terrain positions and step heights.
    Computed directly from the terrain geometry (no simulation needed), so the new inputs are scaled sensibly
    from the first update."""
    probe = BipedEnv(**{**kw, "push": False})
    scans = []
    for h in probe.stair_heights:
        probe.stair_h = h
        scans += [probe.scan(x) for x in np.linspace(-0.6, 2.6, 400)]
    scans = np.array(scans)
    venv.obs_rms.mean[n_old:], venv.obs_rms.var[n_old:] = scans.mean(0), np.maximum(scans.var(0), 1e-2)


def rescale_for_new_task(venv, kw, keep_std):
    """Warm start on a different task. Inputs that never varied in the source task (e.g. the gait clock and
    command for a stand policy, the turn command for a walk policy) have ~zero variance and would be blown up
    to +-10; give them the new task's statistics. The other inputs keep the source policy's scaling."""
    rms = venv.obs_rms
    # sample the command / gait clock / reference inputs as they occur in the new task
    probe = BipedEnv(**{**kw, "push": False})
    rng = np.random.default_rng(0)
    samples = []
    for i in range(200):                                        # 200 episodes' command plans
        probe.reset(seed=10_000 + i)
        for t in range(0, 400, 7):                              # commands change mid-episode
            while probe.schedule and probe.schedule[0][0] <= t:
                _, vx, yaw, g = probe.schedule.pop(0)
                probe.set_command(vx, yaw, g)
            probe.phase = rng.uniform() if probe.cmd[2] > 0.5 else 0.0   # any point of the gait cycle
            samples.append(probe._obs())
    samples = np.array(samples)
    new_mean, new_var = samples.mean(0), samples.var(0)

    # an input is re-scaled if it never varied before, or varies far more in the new task
    changed = (rms.var < 1e-4) | (new_var > 10 * rms.var + 1e-6)
    first_cmd = OBS["command"].start
    changed[:first_cmd] &= rms.var[:first_cmd] < 1e-4       # sensors and gait clock: only if they never varied
    changed[OBS_BASE:] = False                               # height-scan statistics were set separately
    rms.mean[changed] = new_mean[changed]
    rms.var[changed] = np.maximum(new_var[changed], 1e-2)
    if not keep_std:
        # a new skill: let the input statistics adapt quickly, and relearn the reward scale.
        # (Fine-tuning a related skill keeps both, so early falls can't suddenly re-scale the inputs the
        #  pretrained network relies on, and its value estimates stay valid.)
        rms.count = min(rms.count, 1e4)
        venv.ret_rms.mean, venv.ret_rms.var, venv.ret_rms.count = 0.0, 1.0, 1e-4
    print(f"warm start: re-scaled {int(changed.sum())} input dims {list(np.flatnonzero(changed))}")


def make_normalized_env(venv, kw, src, warm_start, keep_std):
    """Observation/reward normalization: fresh, or continued from the source model's saved statistics.
    src: the --resume or --init model (or None); warm_start: True for --init (a different task)."""
    src_vn = normalizer_path(src) if src else None
    if not src_vn:
        return VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    with open(src_vn, "rb") as f:
        old = pickle.load(f)
    venv, n_extra = copy_normalizer(venv, old)
    if n_extra > 0:
        height_scan_stats(venv, kw, venv.obs_rms.mean.shape[0] - n_extra)
        print(f"warm start: {n_extra} new input dims (height scan) added")
    if warm_start:
        rescale_for_new_task(venv, kw, keep_std)
    return venv


# ============================================================================ policy
def new_model(venv, a, logdir):
    """A fresh PPO model. Each update collects n_steps per env, then makes 5 passes over that data in 4
    minibatches; target_kl stops an update early if the policy changes too much.
    The network is two hidden layers of 256 units for the policy and, separately, for the value function.
    log_std_init=-2 starts with small exploration noise (std ~0.14), suited to small residual corrections."""
    n_steps = 512 if a.n_envs >= 4 else 2048                  # rollout length per env
    return PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=max(64, n_steps * a.n_envs // 4), n_epochs=5,
               learning_rate=a.lr or DEFAULT_LR, target_kl=a.target_kl or DEFAULT_TARGET_KL,
               gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1.0,
               policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-2.0),
               tensorboard_log=logdir, seed=a.seed, verbose=1, device="cpu")


def warm_start_weights(model, src, keep_std):
    """Copy the weights of the policy in `src` into `model`. New inputs (height scan) get zero first-layer
    weights, so the warm-started network acts exactly like the source policy until it learns to use them."""
    params = PPO.load(src, device="cpu").get_parameters()
    if not keep_std:
        params["policy"].pop("log_std", None)              # fresh exploration noise for a new task
    target = model.policy.state_dict()
    padded = False
    for k, w in params["policy"].items():
        # a first-layer weight matrix with fewer input columns than the new network: pad with zero columns
        if k in target and w.shape != target[k].shape and w.dim() == 2 and w.shape[0] == target[k].shape[0]:
            pad = target[k].clone().zero_()
            pad[:, :w.shape[1]] = w
            params["policy"][k] = pad
            padded = True
    if padded:
        params.pop("policy.optimizer", None)               # the Adam state has the old shapes
    model.set_parameters(params, exact_match=False)


def resume_model(venv, a, logdir):
    """Load a saved model to continue training it. Its saved learning rate and target KL are kept unless
    --lr / --target-kl are given."""
    overrides = {}
    if a.lr is not None:
        overrides.update(learning_rate=a.lr, lr_schedule=lambda _: a.lr)
    if a.target_kl is not None:
        overrides.update(target_kl=a.target_kl)
    return PPO.load(a.resume, env=venv, tensorboard_log=logdir, device="cpu", custom_objects=overrides)


# ============================================================================ main
def parse_args():
    """Command-line options (python train.py --help lists them with this file's docstring)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=list(TASKS), default="stand")
    p.add_argument("--name", default=None, help="run name (default: task)")
    p.add_argument("--steps", type=float, default=None,
                   help="env steps to train (default: 3e6 stand, 2e7 walk, 1e7 turn/stairs)")
    p.add_argument("--n-envs", type=int, default=max(1, min(16, mp.cpu_count() - 1)))
    src = p.add_mutually_exclusive_group()
    src.add_argument("--resume", default=None, help="continue training this .zip (same run settings)")
    src.add_argument("--init", default=None, help="start a new run from this .zip's weights")
    p.add_argument("--keep-std", action="store_true",
                   help="with --init: keep the source policy's exploration noise and reward scale "
                        "(good when fine-tuning a related skill)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=None,
                   help=f"learning rate (new run: default {DEFAULT_LR}; --resume: default keeps the saved one; "
                        "use ~1e-4 when fine-tuning)")
    p.add_argument("--target-kl", type=float, default=None,
                   help=f"stop each update early if the policy moves too far (default {DEFAULT_TARGET_KL})")
    return p.parse_args()


def run_env_kwargs(a):
    """Environment settings: the source run's when resuming, otherwise the task's."""
    if a.resume:
        path = os.path.join(os.path.dirname(os.path.abspath(a.resume)), "env_kwargs.json")
        if os.path.exists(path):
            print("resume: using the environment settings in", path)
            with open(path) as f:
                return json.load(f)
    return dict(TASKS[a.task][0])


def main():
    """Set up the environments, normalizer and model, train, and save."""
    a = parse_args()
    name = a.name or a.task
    steps = int(a.steps or TASKS[a.task][1])
    mdir, logdir = os.path.join(HERE, "models", name), os.path.join(HERE, "runs")
    os.makedirs(mdir, exist_ok=True)
    kw = run_env_kwargs(a)
    with open(os.path.join(mdir, "env_kwargs.json"), "w") as f:   # play.py rebuilds the same environment
        json.dump(kw, f, indent=2)

    # parallel simulations: separate processes when there are several (SubprocVecEnv), else in-process
    vec_cls = SubprocVecEnv if a.n_envs > 1 else DummyVecEnv
    venv = make_vec_env(BipedEnv, n_envs=a.n_envs, seed=a.seed, env_kwargs=kw, vec_env_cls=vec_cls)
    venv = make_normalized_env(venv, kw, a.resume or a.init, warm_start=bool(a.init), keep_std=a.keep_std)

    # evaluation: same task without sensor noise, sharing the training normalizer's statistics
    eval_env = VecNormalize(make_vec_env(BipedEnv, n_envs=1, seed=a.seed + 1000, env_kwargs={**kw, "obs_noise": 0.0}),
                            norm_obs=True, norm_reward=False, training=False)
    eval_env.obs_rms = venv.obs_rms

    if a.resume:
        model = resume_model(venv, a, logdir)
    else:
        model = new_model(venv, a, logdir)
        if a.init:
            warm_start_weights(model, a.init, a.keep_std)

    try:
        model.learn(total_timesteps=steps, callback=make_callbacks(name, mdir, eval_env, a.n_envs),
                    tb_log_name=name, reset_num_timesteps=not a.resume, progress_bar=False)
    finally:   # also on Ctrl+C
        model.save(os.path.join(mdir, "latest"))
        venv.save(os.path.join(mdir, "vecnormalize.pkl"))
        print(f"saved {mdir}/latest.zip and vecnormalize.pkl")


if __name__ == "__main__":
    main()
