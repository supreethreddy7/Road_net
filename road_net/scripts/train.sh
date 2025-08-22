#!/usr/bin/env bash
set -euo pipefail
python -m road_net.train --data-dir data --img-size 64 64 --batch-size 32 --epochs 20 --val-split 0.2 --out-dir outputs
