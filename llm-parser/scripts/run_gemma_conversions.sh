#!/usr/bin/env bash
set -euo pipefail
ROOT=$(dirname "$0")/..
cd "$ROOT"

SRC_GGUF="/home/shri/learning/llm/gemma-4-E2B-it-Q4_K_M.gguf"
DEST_GGUF_LLMD="shelf/configs/gemma-4-E2B-it-Q4_K_M.llm"

SRC_SAT_FLD="gemma-4-E2B-it/model.safetensors"
DEST_SAFELL="shelf/configs/gemma-4-E2B-it-model.llm"

if [ -f "$SRC_GGUF" ]; then
  echo "Converting GGUF: $SRC_GGUF -> $DEST_GGUF_LLMD"
  cargo run --bin llm_convert -- "$SRC_GGUF" "$DEST_GGUF_LLMD" --compress || { echo "GGUF conversion failed"; exit 1; }
else
  echo "GGUF source not found: $SRC_GGUF"
fi

if [ -f "$SRC_SAT_FLD" ]; then
  echo "Converting SafeTensors: $SRC_SAT_FLD -> $DEST_SAFELL"
  cargo run --bin llm_convert -- "$SRC_SAT_FLD" "$DEST_SAFELL" --compress || { echo "SafeTensors conversion failed"; exit 1; }
else
  echo "SafeTensors source not found: $SRC_SAT_FLD"
fi

# Validate by reading headers
python3 - <<'PY'
import json
from llm_parser import LlmReader
import sys

for path in [
    'shelf/configs/gemma-4-E2B-it-Q4_K_M.llm',
    'shelf/configs/gemma-4-E2B-it-model.llm'
]:
    try:
        r = LlmReader(path)
        print('Loaded', path, 'arch=', r.metadata.architecture, 'tensors=', len(r.tensors))
        for t in r.tensors[:3]:
            print('  ', t.name, 'size=', t.size_bytes, 'scales=', len(t.scale_factors))
    except Exception as e:
        print('Failed to load', path, e)
PY
