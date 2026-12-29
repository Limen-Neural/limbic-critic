#!/usr/bin/env bash
set -euo pipefail

scratch=$(mktemp -d /tmp/limbic-critic-package.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export CARGO_TARGET_DIR="$scratch/target"

# Keep Cargo's normal package verification and use the archive it just built.
cargo package --allow-dirty --locked
mkdir -p "$scratch/limbic-critic" "$scratch/consumer/src"
tar -xzf "$CARGO_TARGET_DIR"/package/limbic-critic-*.crate \
    -C "$scratch/limbic-critic" --strip-components=1
cp .github/scripts/package-consumer.rs "$scratch/consumer/src/main.rs"

cat > "$scratch/consumer/Cargo.toml" <<'TOML'
[package]
name = "limbic-critic-package-consumer"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
limbic-critic = { path = "../limbic-critic", default-features = false }
TOML

# The checkout's rust-toolchain.toml no longer applies after changing directory.
if command -v rustup >/dev/null; then
    toolchain=$(rustup show active-toolchain)
    export RUSTUP_TOOLCHAIN="${toolchain%% *}"
fi

cd "$scratch/consumer"
cargo run --features limbic-critic/std
cargo run --features limbic-critic/libm
