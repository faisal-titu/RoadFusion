#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate || true
python -m roadfusion.engine.train --config configs/dummy.yaml
