#!/bin/bash

set -e

PROJECT_ROOT="/mnt/DATADRIVE0/Rajnish_B24DS024/ml_project/FakeShield"

cd "$PROJECT_ROOT"

while true
do
    echo
    echo "========================================"
    echo " Starting fresh MFLM 10-image batch"
    echo "========================================"
    echo

    docker run --rm --gpus all \
      -e PYTHONPATH=/workspace/ml_project/FakeShield/MFLM \
      -v /mnt/DATADRIVE0/Rajnish_B24DS024/ml_project:/workspace/ml_project \
      -w /workspace/ml_project/FakeShield \
      fakeshield-mflm-runtime:1.1 \
      python3 webwarriors/experiments/phase2/run_mflm_10.py

    echo
    echo "Batch finished. Checking progress..."
    echo

    PROCESSED=$(find webwarriors/experiments/phase2/results/mflm \
      -maxdepth 1 -type f -name '*.png' | wc -l)

    echo "MFLM masks currently available: $PROCESSED / 500"

    if [ "$PROCESSED" -ge 500 ]; then
        echo
        echo "========================================"
        echo " ALL 500 MFLM MASKS ARE COMPLETE"
        echo "========================================"
        break
    fi

    echo
    echo "Starting next fresh MFLM process..."
    echo
done
