# ── dotllm Production Dockerfile ──────────────────────────────────────────────
# Multi-arch compatible: linux/amd64, linux/arm64
#
# Build: make docker
# Run:   docker compose up -d

# ── Stage 1: Build ───────────────────────────────────────────────────────────
FROM rust:slim-bookworm AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        pkg-config \
        libssl-dev \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /usr/src/dotllm
COPY . .

# Compile dotllm
RUN cargo build --release -p llm-cli

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the built binary from the builder stage
COPY --from=builder /usr/src/dotllm/target/release/llm-cli /usr/local/bin/llm-cli
RUN chmod +x /usr/local/bin/llm-cli

# Expose HTTP server + peer TCP ports
EXPOSE 8080
EXPOSE 9091

# Health check
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -sf http://localhost:8080/ > /dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/llm-cli"]
