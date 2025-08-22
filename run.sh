#!/usr/bin/env bash
set -e
python src/train_hybrid.py
uvicorn app.api:app --host 0.0.0.0 --port 8000
