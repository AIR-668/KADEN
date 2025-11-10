#!/usr/bin/env bash
set -euo pipefail
echo "[RUN] smoke-train"
python repro/smoke/train_smoke.py | tee -a outputs/logs/smoke_train.log
