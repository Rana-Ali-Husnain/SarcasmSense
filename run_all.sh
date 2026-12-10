#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/src"
python prepare_data.py && python train.py && python evaluate.py && python export_web.py
