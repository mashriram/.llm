# dotllm — Cross-Platform Build System
# Run `make help` for usage.
#
# Targets follow the pattern: build-<os>-<arch>
# All 6 tier-1 platforms are covered.

BINARY   = dotllm
CARGO    = cargo
RELEASE  = --release
PKG      = -p llm-cli

.PHONY: help build test test-verbose clean \
        build-linux-amd64 build-linux-arm64 \
        build-mac-arm64 build-mac-amd64 \
        build-windows-amd64 build-windows-arm64 \
        build-all \
        docker docker-multiarch docker-run docker-stop \
        install-local

# ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  dotllm Build System — Tier-1 Platform Coverage"
	@echo "  ──────────────────────────────────────────────────────────────"
	@echo "  make build               Native release binary (current machine)"
	@echo ""
	@echo "  Linux:"
	@echo "    make build-linux-amd64   Linux x86-64  (servers, desktops)"
	@echo "    make build-linux-arm64   Linux ARM64   (Raspberry Pi, Jetson, ARM servers)"
	@echo ""
	@echo "  macOS:"
	@echo "    make build-mac-arm64     macOS Apple Silicon (M1/M2/M3/M4)"
	@echo "    make build-mac-amd64     macOS Intel x86-64"
	@echo ""
	@echo "  Windows:"
	@echo "    make build-windows-amd64 Windows x86-64   (requires mingw-w64)"
	@echo "    make build-windows-arm64 Windows ARM64    (Surface Pro X, Snapdragon PCs)"
	@echo ""
	@echo "  make build-all           Build all 6 platforms at once"
	@echo ""
	@echo "  make test                Run full test suite"
	@echo "  make docker              Build Docker image (native arch)"
	@echo "  make docker-multiarch    Build multi-arch image (amd64 + arm64)"
	@echo "  make docker-run          Start 3-node cluster via docker compose"
	@echo "  make install-local       Install to ~/.local/bin/dotllm"
	@echo "  make clean               Remove build artifacts"
	@echo ""
	@echo "  Auto-discovery: dotllm nodes on the same LAN find each other"
	@echo "  automatically. Just run 'dotllm serve --model <path>' on each"
	@echo "  machine and they will self-form a cluster within 3 seconds."
	@echo ""

# ── Native build (whatever this machine is) ───────────────────────────────────
build:
	$(CARGO) build $(RELEASE) $(PKG)
	cp target/release/llm-cli target/release/$(BINARY)
	@echo "→ Binary: target/release/$(BINARY)"

# ── Linux ─────────────────────────────────────────────────────────────────────
build-linux-amd64:
	$(CARGO) build $(RELEASE) $(PKG) --target x86_64-unknown-linux-gnu
	mkdir -p target/x86_64-unknown-linux-gnu/release
	cp target/x86_64-unknown-linux-gnu/release/llm-cli target/x86_64-unknown-linux-gnu/release/$(BINARY)
	@echo "→ Binary: target/x86_64-unknown-linux-gnu/release/$(BINARY)"

build-linux-arm64:
	$(CARGO) build $(RELEASE) $(PKG) --target aarch64-unknown-linux-gnu
	mkdir -p target/aarch64-unknown-linux-gnu/release
	cp target/aarch64-unknown-linux-gnu/release/llm-cli target/aarch64-unknown-linux-gnu/release/$(BINARY)
	@echo "→ Binary: target/aarch64-unknown-linux-gnu/release/$(BINARY)"

# ── macOS ─────────────────────────────────────────────────────────────────────
build-mac-arm64:
	$(CARGO) build $(RELEASE) $(PKG) --target aarch64-apple-darwin
	mkdir -p target/aarch64-apple-darwin/release
	cp target/aarch64-apple-darwin/release/llm-cli target/aarch64-apple-darwin/release/$(BINARY)
	@echo "→ Binary: target/aarch64-apple-darwin/release/$(BINARY)"

build-mac-amd64:
	$(CARGO) build $(RELEASE) $(PKG) --target x86_64-apple-darwin
	mkdir -p target/x86_64-apple-darwin/release
	cp target/x86_64-apple-darwin/release/llm-cli target/x86_64-apple-darwin/release/$(BINARY)
	@echo "→ Binary: target/x86_64-apple-darwin/release/$(BINARY)"

# ── Windows ───────────────────────────────────────────────────────────────────
# AMD64: requires `mingw-w64` on Linux/macOS or MSVC toolchain on Windows
build-windows-amd64:
	$(CARGO) build $(RELEASE) $(PKG) --target x86_64-pc-windows-gnu
	mkdir -p target/x86_64-pc-windows-gnu/release
	cp target/x86_64-pc-windows-gnu/release/llm-cli.exe target/x86_64-pc-windows-gnu/release/$(BINARY).exe
	@echo "→ Binary: target/x86_64-pc-windows-gnu/release/$(BINARY).exe"

# ARM64: requires `llvm-mingw` or MSVC ARM64 toolchain
build-windows-arm64:
	$(CARGO) build $(RELEASE) $(PKG) --target aarch64-pc-windows-gnullvm
	mkdir -p target/aarch64-pc-windows-gnullvm/release
	cp target/aarch64-pc-windows-gnullvm/release/llm-cli.exe target/aarch64-pc-windows-gnullvm/release/$(BINARY).exe
	@echo "→ Binary: target/aarch64-pc-windows-gnullvm/release/$(BINARY).exe"

# ── Build everything ──────────────────────────────────────────────────────────
build-all: build-linux-amd64 build-linux-arm64 \
           build-mac-arm64 build-mac-amd64 \
           build-windows-amd64 build-windows-arm64
	@echo ""
	@echo "All 6 platform binaries built."

# ── Tests ─────────────────────────────────────────────────────────────────────
test:
	$(CARGO) test -- --nocapture

test-verbose:
	$(CARGO) test -- --nocapture --test-threads=1

# ── Docker ───────────────────────────────────────────────────────────────────
docker: build
	docker build -t dotllm-node:latest .

# Requires: docker buildx with binfmt_misc support (qemu)
docker-multiarch: build-linux-amd64 build-linux-arm64
	docker buildx build \
		--platform linux/amd64,linux/arm64 \
		-t dotllm-node:latest \
		--load \
		.

docker-run: docker
	docker compose up -d
	@echo "Cluster running → http://localhost:8080/"

docker-stop:
	docker compose down

# ── Local install ─────────────────────────────────────────────────────────────
install-local: build
	mkdir -p ~/.local/bin
	cp target/release/$(BINARY) ~/.local/bin/$(BINARY)
	@echo "Installed → ~/.local/bin/$(BINARY)"
	@echo "Ensure ~/.local/bin is on your PATH."

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	$(CARGO) clean
	docker compose down 2>/dev/null || true
