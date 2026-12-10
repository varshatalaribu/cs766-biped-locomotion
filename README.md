# HipV5 Biped Locomotion with Deep Reinforcement Learning

This project trains control policies for the HipV5 6-DOF biped robot in MuJoCo. A single PPO
(Stable-Baselines3) setup is used for every behaviour: standing, walking with push recovery, turning, stair
climbing, jumping, and getting back up after a fall. Two additional environments, a snow-covered floor and a
hill, test the same walking controller under harder conditions. All policies run on the provided robot model
`pkg/hipv5.xml` without changes to its structure.

## Setup

The project requires Python 3.10 or newer. On macOS, install it with `brew install python@3.12` if needed.

Clone the repository and run the setup script:

```
git clone https://github.com/varshatalaribu/cs766-biped-locomotion.git
cd cs766-biped-locomotion
bash setup.sh
```

`setup.sh` creates a local virtual environment in `.venv/`, installs everything from `requirements.txt`, and
copies `vscode_config/` into `.vscode/` for the VS Code run configurations. Activate the environment before
running anything:

```
source .venv/bin/activate
```

In VS Code, select the interpreter with **Cmd+Shift+P > Python: Select Interpreter > ./.venv**. Check the
installation with `python biped_env.py`, which runs a self-test of every task and terrain.

## Results

Each policy was evaluated over repeated autonomous runs with randomised physics and random torso pushes. No
manual input or repositioning is used at any point.

| Behaviour | Policy | Result |
|---|---|---|
| Stand | `models/stand/best_model.zip` | 20 s under random pushes, no fall, 1 cm drift |
| Walk and push recovery | `models/walk/latest.zip` | 11/11 runs without falling, ~91 steps over 4.3 m |
| Turn | `models/turn/latest.zip` | +96° left, −121° right in 15 s |
| Stairs | `models/stairs2/best_model.zip` | 2.0 cm steps 20/20, 2.5 cm 19/20, 3.0 cm 16/20 |
| Jump | `models/jump_natural/best_model.zip` | 60/60 landings standing, 0.13 s fully airborne |
| Fall recovery | `models/recover3/best_model.zip` | 18/20 get-ups from lying face down |
| Backflip | `models/flip/best_model.zip` | 17/20 full flips landed standing; 369° of rotation, 0.78 s airborne |
| Walking on snow | `models/snow/latest.zip` | 9/10 runs on packed snow, where the flat-ground policy manages 0/10 |
| Walking up a hill | `models/slope/latest.zip` | 9/10 reach the top of a 10° ramp |

Videos of each behaviour are in `videos/`.

## Running the experiments

Run these commands from the repository root with the environment activated.

### Playback and video

Watch a policy in a live 3D viewer (macOS requires `mjpython`):

```
mjpython play.py models/walk/latest.zip --viewer
```

Record a video instead:

```
python play.py models/walk/latest.zip --demo --no-stop --record videos/walk_demo.mp4 --seconds 25
python play.py models/turn/latest.zip --turn-demo --record videos/turn_demo.mp4 --seconds 25
python play.py models/stairs2/best_model.zip --demo --no-stop --stairs 2.5 --record videos/stairs_demo.mp4 --seconds 25
python play.py models/jump_natural/best_model.zip --jump-demo --record videos/jump_natural_demo.mp4 --seconds 12
python play.py models/recover3/best_model.zip --record videos/recover_demo.mp4 --seconds 10
python play.py models/flip/best_model.zip --record videos/flip_demo.mp4 --seconds 5
python play.py models/snow/latest.zip --demo --snow 0.4 --record videos/snow_demo.mp4 --seconds 20
python play.py models/slope/latest.zip --demo --no-stop --no-push --slope 8 --record videos/slope_demo.mp4 --seconds 17
```

`play.py` prints the number of foot touchdowns, the distance walked, and whether the robot fell.

### Training

Standing is trained first; every other walking behaviour is fine-tuned from an earlier policy.

```
python train.py --task stand
python train.py --task walk  --init models/stand/best_model.zip
python train.py --task turn  --init models/walk/latest.zip --keep-std --lr 1e-4
python train.py --task stairs --init models/walk/latest.zip --keep-std --lr 1e-4
python train.py --task snow  --init models/walk/latest.zip --keep-std --lr 1e-4
python train.py --task slope --init models/stairs2/best_model.zip --keep-std --lr 1e-4
python train.py --task jump_natural --init models/stand/best_model.zip --keep-std
python train.py --task flip --init models/stand/best_model.zip
python train.py --task recover
```

`--init` starts a new run from another policy's weights; `--keep-std` preserves its exploration level;
`--resume` continues a run with its saved settings. Training writes to `models/<run>/` and TensorBoard logs to
`runs/`. Each policy must be loaded with the observation scaling saved beside it, which `play.py` handles
automatically.

Fall recovery is trained in three stages, each continuing from the last at a lower learning rate:

```
python train.py --task recover
python train.py --task recover --name recover2 --init models/recover/best_model.zip --keep-std --lr 1e-4 --steps 3e7
python train.py --task recover --name recover3 --init models/recover2/best_model.zip --keep-std --lr 1e-4 --steps 1e7
```

## How it works

The policy outputs six joint-angle offsets that are added to a reference pose and sent to the robot's position
servos, rather than commanding joint angles directly. Standing uses a fixed reference pose, walking uses a
stepping rhythm driven by a gait clock, and jumping, fall recovery and the backflip use fixed motion sequences
found by search. The observation has 37 values: torso orientation and rotation rate, joint positions and velocities, the
previous action, body-frame velocity, foot contacts, the gait clock, and the commanded speed and turn rate.
Rewards combine staying upright and at the right height with tracking the commanded velocity, keeping foot
contacts in step with the gait clock, and penalties for slipping, drifting sideways, and jerky motion.

Each policy is trained with randomised friction, torso mass, and servo gain, with sensor noise and random torso
pushes, so it does not depend on exact physics values.

Stairs and hills add a five-point height scan of the ground ahead of the robot. A policy without it tripped on
step edges and did not improve with training.

Jumping, fall recovery and the backflip all begin with a cross-entropy search over sequences of joint targets,
run on the simulator without any policy. For jumping, the search finds a crouch-and-extend motion that leaves
the ground but cannot land upright. For fall recovery, it finds a motion that rolls the robot from lying face
down into an upright crouch and then throws it to standing height, overshooting and toppling over. For the
backflip, it finds a take-off that turns about 377° and lands on its back. In each case the policy is then
trained to correct that motion, which is what turns an unreliable open-loop trajectory into a repeatable
behaviour.

The backflip depends on tucking. Folding the legs in mid-air cuts the robot's pitch inertia to about 57% of its
standing value, so the same push off the ground spins it roughly 1.75 times faster. Take-offs searched without
a tuck top out near 245° of rotation, which is not enough for a flip; with one they reach 377°. The flip and
fall-recovery policies are both warm-started from the standing policy, which already knows how to absorb a
landing and balance; trained from scratch, the flip policy rotated correctly but never landed.

## Repository layout

```
biped_env.py   MuJoCo environment: tasks, terrains, rewards, randomisation
train.py       PPO training with parallel environments and checkpointing
play.py        Playback: live viewer or video recording
pkg/           Robot model (hipv5.xml) and the staircase variant
models/        Trained policies, each with its observation scaling and settings
videos/        Recorded demonstrations
runs/          TensorBoard logs
```

Snow floors and hills are generated at runtime by `biped_env.py` from the base model, so only the staircase
variant is stored as a separate file.
