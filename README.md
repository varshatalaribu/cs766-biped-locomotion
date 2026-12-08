# CS 766 Term Project: HipV5 Biped Locomotion (Deep RL)

PPO controller (Stable-Baselines3) for the HipV5 6-DOF biped in MuJoCo: standing, walking with push recovery,
turning and stair climbing, each shown in `videos/`.

## Results

All numbers are from autonomous runs with random torso pushes, measured with `play.py` / the evaluation scripts.

| Skill | Policy in this repo | Result |
|---|---|---|
| Stand | `models/stand/best_model.zip` | 20 s with random pushes, no fall, 1 cm drift |
| Walk + push recovery (mandatory) | `models/walk/latest.zip` | 11/11 runs without a fall; ~4.3 m in 22 s (~91 steps), stand → walk with one controller |
| Turn (bonus) | `models/turn/latest.zip` | +96° left / −121° right in 15 s at a 0.4 rad/s command (no hip-yaw joint, so turning is slower than commanded) |
| Stairs (bonus) | `models/stairs2/best_model.zip` | 6-step staircase: 2.0 cm 20/20, 2.5 cm 19/20, 3.0 cm 16/20 reached the top without falling |
| Fall recovery (bonus) | — | Not feasible with the model's ±45° hip-pitch range (see Method) |

Demo videos: `videos/stand.mp4`, `videos/walk_demo.mp4`, `videos/turn_demo.mp4`, `videos/stairs_demo.mp4`.

## Setup (macOS, VS Code)

1. Open this folder in VS Code (**File > Open Folder…**). Install the recommended extensions when prompted.
2. Open the VS Code terminal (**Ctrl+`**) and run `bash setup.sh` once. It creates `.venv/`, installs everything from
   `requirements.txt`, and copies `vscode_config/` into `.vscode/` (run configurations and tasks).
   Needs Python 3.10+. If setup says it's missing: `brew install python@3.12`.
3. **Cmd+Shift+P > Python: Select Interpreter > ./.venv**.

Command-line equivalent: `bash setup.sh`, then `source .venv/bin/activate`.

## Running (Run and Debug panel, or the commands below)

| Goal | Command |
|---|---|
| Test the environment | `python biped_env.py` |
| Train standing / push recovery | `python train.py --task stand` |
| Train walking (warm start) | `python train.py --task walk --init models/stand/best_model.zip` |
| Record the demo video | `python play.py models/walk/latest.zip --demo --no-stop --record videos/walk_demo.mp4 --seconds 25` |
| Fine-tune a policy (stable settings) | `python train.py --task walk --name walk2 --resume models/walk/latest.zip --lr 1e-4 --steps 5e6` |
| Live 3D viewer | `mjpython play.py models/walk/latest.zip --viewer` (macOS needs `mjpython`) |
| Train turning (bonus) | `python train.py --task turn --init models/walk/latest.zip --keep-std --lr 1e-4` |
| Record the turning demo | `python play.py models/turn/latest.zip --turn-demo --record videos/turn_demo.mp4 --seconds 25` |
| Train stair climbing (bonus) | `python train.py --task stairs --init models/walk/latest.zip --keep-std --lr 1e-4` |
| Improve the stairs policy further | `python train.py --task stairs --name stairs3 --init models/stairs2/best_model.zip --keep-std --lr 5e-5` |
| Record the stairs demo | `python play.py models/stairs2/best_model.zip --demo --no-stop --stairs 2.5 --record videos/stairs_demo.mp4 --seconds 25` |
| Watch training curves | Run task **TensorBoard**, open http://localhost:6006 |
| Original model checks | `cd pkg && python check_model.py` |

`play.py` prints the number of foot touchdowns (steps), the distance walked, and whether the robot fell.

`--resume` continues a run with its saved learning rate and environment settings (`env_kwargs.json` next to the model);
pass `--lr` to change the learning rate. `--init` starts a new run on `--task` from another policy's weights.
`--task stairs` uses the round-2 settings described under Method (`stairs2`); round 1 (`models/stairs`, not in the repo)
was trained with steps of 0–2.5 cm and started from `models/walk/latest.zip`.

## Files

| Path | Purpose |
|---|---|
| `pkg/hipv5.xml` | MuJoCo model (provided, unmodified) |
| `pkg/hipv5_stairs.xml` | Modified model: the same robot plus a 6-step staircase (2 cm steps, 20 cm deep). Training builds variants with 0–3 cm steps the same way (`biped_env.stairs_xml`) |
| `biped_env.py` | Gymnasium environment: residual control on a gait clock, push disturbances, domain randomization, anti-sliding rewards |
| `train.py` | PPO training with parallel environments, observation normalization, checkpoints, evaluation |
| `play.py` | Playback: mp4 recording or live viewer |
| `models/<run>/` | Trained policies. Each `.zip` is used with its observation scaling (`best_model.zip` + `best_vecnormalize.pkl`, `latest.zip` + `vecnormalize.pkl`; `play.py` picks the right one. `models/stand` has no `best_vecnormalize.pkl`, so its `vecnormalize.pkl` is used and a warning is printed) and `env_kwargs.json`. Only the final policies are in the repo; training checkpoints are not |
| `runs/` | TensorBoard logs (created by training; not in the repo) |

## Method

- **Action:** 6 joint-angle residuals (±25°) added to a reference trajectory. "Stand" uses the stand keyframe; "walk" uses a
  stepping rhythm (lateral hip-roll sway, swing knee/hip lift, 0.5 s period). Targets go to the model's position servos.
- **Observation (37):** torso up-vector, gyro, joint positions and velocities, previous action, body-frame velocity,
  foot contacts, gait clock (sin/cos), command (vx, yaw rate, gait on/off), reference offsets.
- **Reward:** upright, height, velocity tracking, contact-follows-clock, swing-foot clearance, penalties for foot slip,
  lateral drift, torque and jerky actions. A fall ends the episode with a −10 penalty.
- **One controller for everything:** the walking policy is trained on episodes that stand the whole time, walk the whole
  time, or stand → start walking → stop, with the command (vx, yaw rate, gait on/off) as input. `--demo` shows
  stand 3 s → walk → stand 3 s with random pushes, with no manual intervention.
- **Turning (bonus):** the robot has no hip-yaw joint, so turning has to come from uneven stride and hip-roll
  timing. The walking policy is fine-tuned with turn-rate commands in ±0.4 rad/s (25% straight), changing
  direction mid-walk, and rewarded for matching the commanded yaw rate.
- **Stairs (bonus):** the walking policy is fine-tuned on a 6-step staircase whose step height is drawn per
  episode from {0, 1, 1.5, 2, 2.5} cm. Body height, swing-foot clearance and the fall check are measured from the
  ground under the robot. A blind policy (no terrain sensing) tripped on step edges and did not improve with
  training, so the stairs policy also gets a 5-point height scan (terrain height 5 cm behind to 20 cm ahead,
  relative to the ground under the robot). It is warm-started from the walking policy with zero first-layer
  weights for the new inputs, so it starts out acting exactly like the walking policy. A second round
  (`stairs2`) weights the step heights toward 2–3 cm, starts a third of episodes partway up the stairs, and
  makes 60% of episodes stand-then-walk, to practise the transition where several falls happened.
- **Fall recovery (investigated, not feasible as modelled):** 60 simulated falls (22 back, 29 front, 9 side) and a
  cross-entropy search over joint-target sequences found no way to stand up with the model's ±45° hip-pitch range.
  Widening it to ±90° allowed one tumble-style get-up from the back that worked from 1 of 22 back-lying states.
- **Robustness:** random torso pushes (1–3 N, 0.05–0.15 s) every 2–4 s; random friction (±), torso mass (±10%), servo gain (±15%);
  sensor noise.
