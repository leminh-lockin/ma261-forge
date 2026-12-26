#!/bin/bash
# Retries after crashes; finished lectures are skipped.
cd "$(dirname "$0")/.."; export LD_LIBRARY_PATH=$(echo $PWD/.venv/lib/python3.12/site-packages/nvidia/*/lib | tr ' ' ':')
for i in 1 2 3 4 5; do .venv/bin/python pipeline/transcribe.py ~/Downloads/Chenflix_MA261/raw data/transcripts >> state/transcribe.log 2>&1 && exit 0; sleep $((i*20)); done
