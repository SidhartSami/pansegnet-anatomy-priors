#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip
pip install flake8 pytest
python tests/run_all.py
