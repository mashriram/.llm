#!/usr/bin/env bash
# dotllm one-line installer
# Usage:  curl -sSf https://your-host/install.sh | bash
# Or:     ./install.sh [--prefix /usr/local]

set -euo pipefail

BINARY="dotllm"
PREFIX="${1:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
REPO="https://github.com/your-org/dotllm"  # update with real URL before publishing

# ── Detect OS / Arch ─────────────────────────────────────────────────────────
OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Linux*)
    case "$ARCH" in
      x86_64)  TARGET="x86_64-unknown-linux-gnu" ;;
      aarch64) TARGET="aarch64-unknown-linux-gnu" ;;
      *) echo "Unsupported arch: $ARCH"; exit 1 ;;
    esac
    EXT=""
    ;;
  Darwin*)
    case "$ARCH" in
      arm64)   TARGET="aarch64-apple-darwin" ;;
      x86_64)  TARGET="x86_64-apple-darwin" ;;
      *) echo "Unsupported arch: $ARCH"; exit 1 ;;
    esac
    EXT=""
    ;;
  MINGW*|MSYS*|CYGWIN*)
    TARGET="x86_64-pc-windows-gnu"
    EXT=".exe"
    ;;
  *)
    echo "Unsupported OS: $OS"
    exit 1
    ;;
esac

# ── Check for pre-built release or build from source ─────────────────────────
echo ""
echo "  dotllm — Unified Inference Engine Installer"
echo "  ──────────────────────────────────────────"
echo "  Platform : $OS / $ARCH"
echo "  Target   : $TARGET"
echo "  Install  : $BIN_DIR/$BINARY$EXT"
echo ""

if command -v cargo &>/dev/null; then
  echo "Cargo detected — building from source..."
  cargo build --release -p llm-cli
  SRC="target/release/llm-cli$EXT"
else
  # Attempt to download a pre-built binary
  VERSION="${DOTLLM_VERSION:-latest}"
  DOWNLOAD_URL="$REPO/releases/$VERSION/download/${BINARY}-${TARGET}${EXT}"
  echo "Downloading $BINARY from $DOWNLOAD_URL ..."
  TMP="$(mktemp)"
  if command -v curl &>/dev/null; then
    curl -fsSL "$DOWNLOAD_URL" -o "$TMP"
  elif command -v wget &>/dev/null; then
    wget -q "$DOWNLOAD_URL" -O "$TMP"
  else
    echo "Neither curl nor wget found. Install cargo or curl and retry."
    exit 1
  fi
  SRC="$TMP"
fi

# ── Install ───────────────────────────────────────────────────────────────────
mkdir -p "$BIN_DIR"
cp "$SRC" "$BIN_DIR/$BINARY$EXT"
chmod +x "$BIN_DIR/$BINARY$EXT"

echo ""
echo "  ✓ Installed: $BIN_DIR/$BINARY$EXT"
echo ""
echo "  Quick start:"
echo "    dotllm probe-hardware"
echo "    dotllm serve --model /path/to/model.llm"
echo "    dotllm chat --model /path/to/model.llm"
echo ""

# PATH hint
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
  echo "  Add $BIN_DIR to your PATH:"
  echo "    echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> ~/.bashrc && source ~/.bashrc"
  echo ""
fi
