#!/usr/bin/env bash
# Waits for the Kaggle V7 student+MedSigLIP kernel to stop, then downloads its outputs (outside the repo).
cd /home/hash/mini/SkinNova/skinnova; set -a; . ./.env; set +a; K=~/.local/bin/kaggle; O=~/skinnova-data/kaggle_out/v7
while timeout 60 $K kernels status harsh11067/skinnova-v7-student-med 2>&1 | grep -q "RUNNING\|QUEUED"; do sleep 600; done
timeout 60 $K kernels status harsh11067/skinnova-v7-student-med 2>&1 | grep -v outdated; mkdir -p $O
timeout 3600 $K kernels output harsh11067/skinnova-v7-student-med -p $O 2>&1 | grep -v outdated | tail -3; ls -la $O; echo FETCH_END
