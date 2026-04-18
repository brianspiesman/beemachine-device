#!/usr/bin/env bash
# Start the Bee Camera Trap server on the Raspberry Pi.
# Open the printed URL on your laptop browser.

set -e

IP=$(hostname -I | awk '{print $1}')
PORT=8000

echo "======================================"
echo "  Bee Camera Trap — Science Fair Demo"
echo "======================================"
echo ""
echo "  Open this URL on your laptop:"
echo "  http://${IP}:${PORT}"
echo ""
echo "======================================"
echo ""

cd "$(dirname "$0")"

# Activate virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

exec python3 -m uvicorn server:app --host 0.0.0.0 --port "${PORT}"
