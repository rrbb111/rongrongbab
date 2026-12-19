#!/bin/zsh
set -e
cd "${0:A:h}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/bin/python}"
"$PYTHON_BIN" -m pip install -r requirements.txt
echo "打开 http://127.0.0.1:8765 ，按 Ctrl+C 停止。"
"$PYTHON_BIN" app.py --port 8765
