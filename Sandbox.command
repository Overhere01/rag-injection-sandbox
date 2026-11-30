#!/bin/zsh
# Double-click to start RAG Injection Sandbox.
# Starts Ollama if it isn't running, starts the app, and opens it in your
# browser. Close this Terminal window (or press Ctrl-C) to stop the app.

cd "$(dirname "$(realpath "$0")")" || exit 1  # the project folder, even via a Desktop shortcut
export PATH="/opt/homebrew/bin:$PATH"

APP_URL="http://localhost:8601"
OLLAMA_URL="http://localhost:11434/api/tags"
up() { curl -s -o /dev/null --max-time 2 "$1"; }

if up "$APP_URL"; then
  echo "The sandbox is already running; opening it."
  open "$APP_URL"
  exit 0
fi

if ! up "$OLLAMA_URL"; then
  echo "Starting Ollama..."
  open -a Ollama
  for _ in {1..30}; do up "$OLLAMA_URL" && break; sleep 1; done
fi
if ! up "$OLLAMA_URL"; then
  echo "Ollama didn't start. Open the Ollama app, then double-click this again."
  read -k1 "?Press any key to close."
  exit 1
fi

echo "Starting RAG Injection Sandbox at $APP_URL"
echo "Keep this window open while you use it; close it to stop the app."
# Headless skips Streamlit's first-run email prompt, which would otherwise
# wait for typing here; the browser is opened below once the app answers.
uv run streamlit run app.py --server.port 8601 --server.headless true &
APP_PID=$!
trap 'kill $APP_PID 2>/dev/null' EXIT INT TERM HUP
for _ in {1..60}; do up "$APP_URL" && break; sleep 1; done
open "$APP_URL"
wait $APP_PID
