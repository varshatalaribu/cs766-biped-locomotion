#!/usr/bin/env bash
# One-time setup: creates .venv in this folder and installs everything (run from VS Code: Terminal > Run Task > Setup environment)
# Steps: copy the VS Code settings, find Python 3.10+, create the virtual environment, install the packages in
# requirements.txt, print the installed versions, and run the environment self-test (python biped_env.py).
set -e                      # stop at the first command that fails
cd "$(dirname "$0")"        # run from this folder, wherever the script is called from
# install VS Code workspace settings (run configs, tasks, interpreter); -n never overwrites existing ones
mkdir -p .vscode && cp -n vscode_config/*.json .vscode/ 2>/dev/null || true
# use the newest suitable Python found on the PATH (3.12 preferred)
PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10+ not found. Install it with:  brew install python@3.12   (or from python.org), then rerun."; exit 1
fi
echo "Using $($PY --version)"
[ -d .venv ] || "$PY" -m venv .venv          # create the virtual environment once
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
# check that the key packages import, and show their versions
.venv/bin/python -c "import mujoco, torch, stable_baselines3; print('mujoco', mujoco.__version__, '| torch', torch.__version__, '| sb3', stable_baselines3.__version__)"
.venv/bin/python biped_env.py                # environment self-test
echo "Setup complete. In VS Code: Cmd+Shift+P > Python: Select Interpreter > ./.venv"
