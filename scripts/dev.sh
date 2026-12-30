#!/data/user/0/ai.antigem/files/usr/bin/bash

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$PROJECT_ROOT"

# Make Termux system packages (Argos/CTranslate2) available to the venv.
export PYTHONPATH="$PREFIX/lib/python3.14/site-packages${PYTHONPATH:+:$PYTHONPATH}"

echo "Starting VOXDUB STUDIO backend..."

python -m uvicorn backend.app.main:app \
    --host 127.0.0.1 \
    --port 8000 &
BACKEND_PID=$!

cleanup() {
    echo "Stopping VOXDUB STUDIO..."
    kill "$BACKEND_PID" 2>/dev/null || true
}

trap cleanup EXIT INT TERM

sleep 2

echo "Starting VOXDUB STUDIO frontend..."

cd "$PROJECT_ROOT/frontend"
pnpm run dev -- --host 0.0.0.0
