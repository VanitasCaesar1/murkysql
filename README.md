# murkysql

AI-native vector search extension for SQLite, written in Rust for safety, performance, and modern tooling.

## Features

- 🚀 **Fast Vector Search**: HNSW, IVF, and flat indexes
- 🎯 **Multiple Distance Metrics**: Cosine, Euclidean, Dot Product, Manhattan
- 💾 **Memory Efficient**: Quantization (f32/f16/i8/binary), Product Quantization
- ⚡ **SIMD Accelerated**: ARM NEON, x86 AVX2/AVX-512
- 📱 **Mobile Optimized**: iOS and Android support
- 🔒 **Memory Safe**: Written in Rust, no buffer overflows or use-after-free bugs

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     SQLite Core (C)                          │
│                  [Unmodified Original]                       │
└──────────────────────┬──────────────────────────────────────┘
                       │ C FFI
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              murkysql Extension (Rust)                       │
│  - Virtual Table Module                                      │
│  - SQL Function Module                                       │
│  - Index Module (HNSW, IVF, Flat)                           │
│  - Vector Storage (Quantization, Compression)               │
│  - SIMD Acceleration                                         │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Build

```bash
# Development build
cargo build

# Optimized release
cargo build --release

# Size-optimized release
cargo build --profile release-small
```

### Cross-compile for mobile

```bash
# iOS
cargo build --release --target aarch64-apple-ios
cargo build --release --target x86_64-apple-ios  # Simulator

# Android
cargo build --release --target aarch64-linux-android
cargo build --release --target armv7-linux-androideabi
```

### Usage

```sql
-- Load extension
SELECT load_extension('libmurkysql.so');

-- Create vector table
CREATE TABLE embeddings (
    id INTEGER PRIMARY KEY,
    content TEXT,
    vector BLOB
);

-- Create vector index
CREATE INDEX idx_vector ON embeddings 
USING murkysql_hnsw(vector)
WITH (
    dimension = 384,
    metric = 'cosine',
    m = 16,
    ef_construction = 200
);

-- Vector search
SELECT 
    id,
    content,
    murkysql_distance(vector, ?1, 'cosine') as distance
FROM embeddings
WHERE murkysql_knn(vector, ?1, 10)
ORDER BY distance
LIMIT 10;

-- Hybrid search (vector + filters)
SELECT * FROM embeddings
WHERE category = 'technical'
  AND date > '2024-01-01'
  AND murkysql_knn(vector, ?1, 20)
ORDER BY murkysql_distance(vector, ?1, 'cosine')
LIMIT 5;
```

## SQL Functions

- `murkysql_distance(vec1, vec2, metric)` - Compute distance between vectors
- `murkysql_similarity(vec1, vec2, metric)` - Compute similarity score
- `murkysql_knn(vector, query, k)` - K-nearest neighbor filter
- `murkysql_normalize(vector)` - Normalize vector to unit length
- `murkysql_quantize(vector, type)` - Quantize vector (f16/i8/binary)
- `murkysql_version()` - Extension version

## Performance Targets (iPhone 14 Pro, 1M vectors, 384 dims)

| Operation | Target | Acceptable |
|-----------|--------|------------|
| Insert | <5ms | <20ms |
| Search (k=10, HNSW) | <50ms | <200ms |
| Brute force (1k vectors) | <10ms | <50ms |
| Index build (100k vectors) | <30s | <120s |

## Memory Usage

| Dataset Size | RAM Usage | Storage |
|--------------|-----------|---------|
| 10k vectors (384d, f32) | ~30MB | ~15MB |
| 100k vectors | ~200MB | ~150MB |
| 1M vectors (quantized i8) | ~500MB | ~400MB |

## Development

### Testing

```bash
cargo test
cargo test --release
```

### Benchmarks

```bash
cargo bench
```

### Code Coverage

```bash
cargo tarpaulin --out Html
```

## License

Apache-2.0

## Contributing

Contributions welcome! Please open an issue or PR.
