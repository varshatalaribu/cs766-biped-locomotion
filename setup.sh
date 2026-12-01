#!/usr/bin/env bash
# One-time setup: creates .venv in this folder and installs everything (run from VS Code: Terminal > Run Task > Setup environment)
set -e
cd "$(dirname "$0")"
# install VS Code workspace settings (run configs, tasks, interpreter)
mkdir -p .vscode && cp -n vscode_config/*.json .vscode/ 2>/dev/null || true
PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10+ not found. Install it with:  brew install python@3.12   (or from python.org), then rerun."; exit 1
fi
echo "Using $($PY --version)"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import mujoco, torch, stable_baselines3; print('mujoco', mujoco.__version__, '| torch', torch.__version__, '| sb3', stable_baselines3.__version__)"
.venv/bin/python biped_env.py
echo "Setup complete. In VS Code: Cmd+Shift+P > Python: Select Interpreter > ./.venv"
