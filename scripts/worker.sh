#!/data/user/0/ai.antigem/files/usr/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# Make Termux system packages available to the project venv.
export PYTHONPATH="$PREFIX/lib/python3.14/site-packages${PYTHONPATH:+:$PYTHONPATH}"

# Load Sherpa-ONNX native libraries on Android/Termux.
export LD_LIBRARY_PATH="$PROJECT_ROOT/.venv/lib/python3.14/site-packages/sherpa_onnx/lib:$PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "Starting VOXDUB STUDIO worker..."

exec "$PROJECT_ROOT/.venv/bin/python" -m backend.app.workers.main
