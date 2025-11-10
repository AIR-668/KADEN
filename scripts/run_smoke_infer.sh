#!/usr/bin/env bash
set -euo pipefail
echo "[RUN] smoke-infer"
python repro/smoke/infer_smoke.py | tee -a outputs/logs/smoke_infer.log
