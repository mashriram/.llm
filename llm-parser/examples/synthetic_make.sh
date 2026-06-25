#!/usr/bin/env bash
set -euo pipefail

# Create a tiny SafeTensors-like file and a GGUF-like file used for examples
ROOT=$(dirname "$0")/..
cd "$ROOT"

# SafeTensors synthetic
python3 - <<'PY'
import json, struct
header = {
  "__metadata__": {"model": "synthetic"},
  "w": {"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}
}
js = json.dumps(header).encode('utf-8')
with open('examples/synthetic_safetensors.bin','wb') as f:
    f.write(struct.pack('<Q', len(js)))
    f.write(js)
    f.write(b'\x00'*16) # 4 floats
PY

# GGUF synthetic produced by Rust tests is also available via tests; create a small placeholder
cat > examples/README.txt <<'TXT'
Run conversion examples:

cargo run --bin llm_convert -- examples/synthetic_safetensors.bin examples/out_synthetic.llm

Note: The GGUF synthetic example is produced by unit tests; see tests/ for details.
TXT

chmod +x examples/synthetic_make.sh

echo "Examples created in examples/"