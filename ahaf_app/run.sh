#!/usr/bin/env bash
# Start the AHAF test bench at http://127.0.0.1:8765 (pass another port as the first argument).
cd "$(dirname "$0")" && exec python3 server.py "${1:-8765}"
