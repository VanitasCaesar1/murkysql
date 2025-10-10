.PHONY: build test clean release install

# Default target
all: build

# Development build
build:
	cargo build

# Run tests
test:
	cargo test

# Benchmarks
bench:
	cargo bench

# Release build
release:
	cargo build --release

# Size-optimized release
release-small:
	cargo build --profile release-small

# Run examples
example:
	cargo run --example simple

# Format code
fmt:
	cargo fmt

# Lint
lint:
	cargo clippy -- -D warnings

# Clean build artifacts
clean:
	cargo clean

# Install locally (macOS)
install: release
	cp target/release/libmurkysql.dylib /usr/local/lib/
	@echo "Installed to /usr/local/lib/libmurkysql.dylib"

# Cross-compile for iOS
ios:
	cargo build --release --target aarch64-apple-ios
	cargo build --release --target x86_64-apple-ios

# Cross-compile for Android
android:
	cargo build --release --target aarch64-linux-android
	cargo build --release --target armv7-linux-androideabi

# Help
help:
	@echo "Available targets:"
	@echo "  build         - Development build"
	@echo "  test          - Run tests"
	@echo "  bench         - Run benchmarks"
	@echo "  release       - Optimized release build"
	@echo "  release-small - Size-optimized release"
	@echo "  example       - Run example"
	@echo "  fmt           - Format code"
	@echo "  lint          - Run clippy"
	@echo "  clean         - Clean build artifacts"
	@echo "  install       - Install extension (macOS)"
	@echo "  ios           - Cross-compile for iOS"
	@echo "  android       - Cross-compile for Android"
