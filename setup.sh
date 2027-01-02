#!/usr/bin/env bash
# One command for Linux and macOS: makes a Python environment in .venv, installs everything into it, and checks the computer.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv || { echo "Python's venv is missing. On Ubuntu:  sudo apt install python3-venv"; exit 1; }
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[data]"
.venv/bin/recovery-loop doctor
echo
echo "Next:  source .venv/bin/activate"
echo "       recovery-loop watch"
