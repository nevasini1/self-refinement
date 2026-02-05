#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Self-Refinement Loop Setup ==="

# 1. Install ollama if not present
if ! command -v ollama &>/dev/null; then
    echo "[1/5] Installing Ollama..."
    brew install ollama
else
    echo "[1/5] Ollama already installed."
fi

# 2. Start ollama server if not running
if ! curl -s http://localhost:11434/api/tags &>/dev/null; then
    echo "[2/5] Starting Ollama server..."
    ollama serve &>/dev/null &
    sleep 3
else
    echo "[2/5] Ollama server already running."
fi

# 3. Pull models
echo "[3/5] Pulling models..."
ollama pull qwen2.5:3b-instruct
ollama pull qwen2.5-coder:3b-instruct

# 4. Install Python dependencies
echo "[4/5] Installing Python dependencies..."
pip install -r requirements.txt

# 5. Download data
echo "[5/5] Downloading benchmark data..."

# ARC-AGI data
if [ ! -d "data/arc/ARC-AGI" ]; then
    echo "  Cloning ARC-AGI dataset..."
    git clone --depth 1 https://github.com/fchollet/ARC-AGI.git data/arc/ARC-AGI
else
    echo "  ARC-AGI data already present."
fi

# GSM8K data via Python/datasets
if [ ! -f "data/gsm8k/test.jsonl" ]; then
    echo "  Downloading GSM8K test set..."
    python3 -c "
from datasets import load_dataset
import json

ds = load_dataset('openai/gsm8k', 'main', split='test')
with open('data/gsm8k/test.jsonl', 'w') as f:
    for item in ds:
        f.write(json.dumps(item) + '\n')
print(f'  Downloaded {len(ds)} GSM8K test problems.')
"
else
    echo "  GSM8K data already present."
fi

echo ""
echo "=== Setup complete! ==="
echo "Run: python main.py --help"
