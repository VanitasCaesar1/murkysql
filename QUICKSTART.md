# murkysql Quick Start

## What is murkysql?

**murkysql** is an AI-native vector search extension for SQLite, written in Rust for:
- Memory safety (no crashes from buffer overflows)
- High performance (SIMD-accelerated distance functions)
- Mobile-first design (iOS, Android support)
- Modern tooling (Cargo, comprehensive testing)

## Project Status

✅ **Foundation Complete** - Core data structures, distance functions, and SQLite FFI are implemented and tested.

🚧 **In Development** - Full SQL integration, HNSW index, and mobile optimization are next.

## File Structure

```
murkysql/
├── Cargo.toml              # Rust dependencies and build config
├── README.md               # Full technical specification
├── PROGRESS.md             # Development progress tracker
├── Makefile                # Build shortcuts
├── src/
│   ├── lib.rs             # Main library entry point
│   ├── vector.rs          # Vector data structures (f32/f16/i8/binary)
│   ├── distance.rs        # Distance functions with SIMD
│   ├── storage.rs         # Vector storage management
│   ├── ffi.rs             # SQLite C FFI bindings
│   └── index/
│       ├── mod.rs         # Index trait
│       ├── flat.rs        # Flat (brute-force) index ✅
│       └── hnsw.rs        # HNSW index (placeholder)
├── examples/
│   └── simple.rs          # Example usage
└── target/
    └── release/
        └── libmurkysql.dylib  # SQLite loadable extension (357KB)
```

## Quick Commands

```bash
cd /Users/vanitascaesar/murkysql

# Build the extension
cargo build --release

# Run tests (8 tests)
cargo test

# Run example
cargo run --example simple

# Format code
cargo fmt

# Lint
cargo clippy

# Cross-compile for iOS
cargo build --release --target aarch64-apple-ios
```

## Current Capabilities

### ✅ Working Now

1. **Vector Operations**
   ```rust
   use murkysql::{Vector, DistanceMetric, compute_distance};
   
   let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
   let v2 = Vector::from_slice(&[0.0, 1.0, 0.0]);
   
   let dist = compute_distance(&v1, &v2, DistanceMetric::Cosine);
   // dist = 1.0 (orthogonal vectors)
   ```

2. **Flat Index Search**
   ```rust
   use murkysql::index::{VectorIndex, FlatIndex};
   
   let mut index = FlatIndex::new(DistanceMetric::Cosine);
   index.insert(1, &vector1).unwrap();
   index.insert(2, &vector2).unwrap();
   
   let results = index.search(&query, k=10).unwrap();
   ```

3. **Vector Quantization**
   ```rust
   let v = Vector::from_slice(&[1.0, -1.0, 0.5]);
   let quantized_i8 = v.quantize_i8();   // 4x memory savings
   let quantized_f16 = v.quantize_f16(); // 2x memory savings
   let binary = v.binarize();            // 32x memory savings
   ```

4. **SQLite Extension**
   ```sql
   -- Load extension (requires SQLite with extension support)
   .load target/release/libmurkysql
   
   -- Check version
   SELECT murkysql_version();  -- Returns "0.1.0"
   ```

### 🚧 Coming Soon

- Full SQL function implementations
- Virtual table support
- HNSW index implementation
- Product quantization
- Memory-mapped storage for large datasets
- iOS/Android SDKs

## Performance

- **Build Time**: <10s incremental, ~30s clean
- **Binary Size**: 357KB (release), can optimize to <150KB
- **Test Time**: <1s for all unit tests
- **Distance Computation**: SIMD-accelerated (NEON/AVX2)

## Dependencies

Core dependencies (all production-ready crates):
- `ndarray` - NumPy-like arrays with rayon parallel processing
- `rayon` - Data parallelism
- `serde` + `bincode` - Serialization
- `simsimd` - SIMD distance functions
- `half` - f16 support
- `libsqlite3-sys` - SQLite FFI bindings
- `memmap2` - Memory-mapped files

## Next Steps

1. **Complete SQL Functions** - Implement full vector blob parsing
2. **HNSW Index** - Fast approximate nearest neighbor search
3. **Virtual Tables** - Native SQLite table integration
4. **Benchmarking** - Performance testing on mobile devices
5. **Documentation** - API docs and tutorials

## Testing the Extension

```bash
# Run example (demonstrates vector operations and search)
cargo run --example simple

# Expected output:
# murkysql v0.1.0
# 
# Distance computations:
# Cosine distance v1-v2: 1
# Cosine distance v1-v3: 0.29289317
# 
# Index contains 3 vectors
# 
# Top 2 nearest neighbors:
#   ID: 1, Distance: 0.0050
#   ID: 3, Distance: 0.2260
```

## Technical Highlights

- **Memory Safety**: Zero unsafe code in core algorithms (unsafe only at FFI boundary)
- **Zero-Cost Abstractions**: High-level Rust compiles to optimal assembly
- **SIMD**: Runtime feature detection for NEON (ARM) and AVX2 (x86)
- **Cross-Platform**: Single codebase for all platforms
- **Modern Rust**: Edition 2021, idiomatic patterns

## Architecture

The extension follows a clean layered architecture:

```
SQLite (C) ←→ FFI Layer ←→ murkysql (Rust)
                            ├── Vector Types
                            ├── Distance Functions (SIMD)
                            ├── Index Implementations
                            └── Storage Management
```

SQLite remains completely unmodified - murkysql is a pure extension.

## Resources

- **README.md** - Full technical specification
- **PROGRESS.md** - Development roadmap and status
- **examples/simple.rs** - Working code examples
- **src/** - Well-documented source code

---

**murkysql** - Bringing AI-native vector search to SQLite, safely and efficiently.
