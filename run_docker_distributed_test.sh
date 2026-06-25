#!/bin/bash
set -e

echo "=== 1. Building local release binary ==="
cargo build --release --bin llm-cli

echo "=== 2. Building Docker images and starting Compose cluster ==="
docker compose build
docker compose up -d

echo "=== 3. Waiting for coordinator and peers to start ==="
sleep 6

echo "=== 4. Checking UIE coordinator startup logs ==="
docker compose logs uie-coordinator

echo "=== 5. Querying Multimodal Input (First time -> Cache Miss expected) ==="
echo "Payload: 'Analyze image: test_image.png'"
curl -s -N -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Analyze image: test_image.png"}], "stream": true}' || true
echo -e "\n--------------------------------------------------"

echo "=== 6. Querying Multimodal Input (Second time -> Cache Hit expected) ==="
echo "Payload: 'Analyze image: test_image.png'"
curl -s -N -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Analyze image: test_image.png"}], "stream": true}' || true
echo -e "\n--------------------------------------------------"

echo "=== 7. Querying Thinking Model with reasoning query ==="
echo "Payload: 'explain quantum computing'"
curl -s -N -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "explain quantum computing"}], "stream": true}' || true
echo -e "\n--------------------------------------------------"

echo "=== 8. Checking Coordinator Logs for Handshake, Partitioning, and Cache Matches ==="
docker compose logs uie-coordinator | grep -E "Initializing|successful|Partitioning|SERVER" || true

echo "=== 9. Cleaning up containers ==="
docker compose down
echo "=== Test execution complete ==="
