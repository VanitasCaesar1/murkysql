# murkysql Architecture

## Overview

murkysql is a high-performance vector search extension for SQLite, designed for AI-native applications with a focus on mobile and embedded systems. This document describes the internal architecture and design decisions.

## Core Components

### 1. Vector Representation (`src/vector.rs`)

The `Vector` type is the fundamental data structure that supports multiple precision formats:

- **F32**: Full precision (32-bit floats) - default for accuracy
- **F16**: Half precision (16-bit floats) - 50% memory savings
- **I8**: 8-bit integers - 75% memory savings with quantization
- **Binary**: 1-bit per dimension - 96.875% memory savings

**Design Decisions:**
- Enum-based representation allows runtime format selection
- Normalization is lazy and cached to avoid redundant computation
- Serialization uses bincode for compact binary format
- All vectors are immutable after creation (except normalization)

### 2. Distance Functions (`src/distance.rs`)

Implements four distance metrics with SIMD acceleration:

- **Cosine Distance**: `1 - (a·b) / (||a|| ||b||)`
- **Euclidean Distance**: `sqrt(Σ(ai - bi)²)`
- **Dot Product**: `Σ(ai * bi)` (for normalized vectors)
- **Manhattan Distance**: `Σ|ai - bi|`

**SIMD Strategy:**
- Runtime CPU feature detection
- ARM NEON for mobile (iOS/Android)
- x86 AVX2 for desktop/server
- Portable fallback for unsupported platforms
- Uses `simsimd` library for optimized implementations

**Performance:**
- 4-8x speedup on ARM NEON
- 8-16x speedup on x86 AVX2
- Automatic dispatch based on CPU capabilities

### 3. Index Structures (`src/index/`)

#### Flat Index (`flat.rs`)
Brute-force exact search implementation.

**Characteristics:**
- O(n) search complexity
- 100% recall (exact results)
- Best for small datasets (<10k vectors)
- No build time required
- Minimal memory overhead

**Use Cases:**
- Development and testing
- Small datasets
- Baseline for accuracy comparison

#### HNSW Index (`hnsw.rs`)
Hierarchical Navigable Small World graph for approximate nearest neighbor search.

**Algorithm:**
- Multi-layer graph structure
- Greedy search with backtracking
- Probabilistic layer assignment
- Bidirectional edge connections

**Parameters:**
- `m`: Maximum connections per node (default: 16)
- `ef_construction`: Search width during build (default: 200)
- `ef_search`: Search width during query (default: 50)
- `ml`: Layer selection multiplier

**Complexity:**
- Build: O(n log n)
- Search: O(log n)
- Memory: O(n * m)

**Trade-offs:**
- Higher `m`: Better recall, more memory
- Higher `ef_construction`: Better graph quality, slower build
- Higher `ef_search`: Better recall, slower queries

#### Lazy Index (`lazy.rs`)
Memory-efficient wrapper with automatic load/unload.

**Features:**
- Memory-mapped storage for large datasets
- LRU cache with configurable budget
- Automatic index eviction under memory pressure
- Transparent load on first access

**Memory Savings:**
- 32x reduction with mmap vs in-memory
- Configurable memory budget (default: 100MB)
- OS-level page cache management

### 4. Storage Layer (`src/storage.rs`)

Manages vector persistence and retrieval.

**Implementations:**
- **In-Memory**: HashMap-based, fast access
- **Memory-Mapped**: File-backed, minimal memory footprint
- **Batch Operations**: Optimized bulk insert/delete

**Design:**
- Copy-on-write semantics
- Atomic operations for thread safety
- Efficient serialization format

### 5. Product Quantization (`src/quantization.rs`)

Compression technique for memory-constrained environments.

**Algorithm:**
1. Split vectors into subvectors
2. Train codebook using k-means
3. Encode vectors as codebook indices
4. Asymmetric distance computation

**Compression:**
- 8-32x memory reduction
- Configurable quality/size trade-off
- Fast distance computation

### 6. SQLite FFI (`src/ffi.rs`)

Bridge between SQLite and Rust implementation.

**Exported Functions:**
- `murkysql_version()`: Version information
- `murkysql_distance(vec1, vec2, metric)`: Distance computation
- `murkysql_similarity(vec1, vec2)`: Similarity score (1 - distance)
- `murkysql_normalize(vec)`: Vector normalization
- `murkysql_quantize(vec, bits)`: Vector quantization

**Virtual Table:**
- Custom `CREATE VIRTUAL TABLE` support
- Automatic index creation
- Transparent vector column handling

**Safety:**
- All FFI boundaries are carefully validated
- Panic-free error handling
- Memory leak prevention with proper cleanup

## Data Flow

### Insert Operation
```
SQL INSERT
    ↓
FFI Layer (ffi.rs)
    ↓
Storage Layer (storage.rs)
    ↓
Index Update (index/*.rs)
    ↓
Disk Persistence (mmap)
```

### Search Operation
```
SQL Query
    ↓
FFI Layer (ffi.rs)
    ↓
Index Search (index/*.rs)
    ↓
Distance Computation (distance.rs)
    ↓
Result Ranking
    ↓
Return to SQLite
```

## Thread Safety

### Current Status
- **Storage**: Thread-safe with interior mutability (`RwLock`)
- **Indexes**: Immutable after build (read-only concurrent access)
- **FFI Layer**: SQLite handles synchronization
- **Distance Functions**: Pure functions (thread-safe)

### Synchronization Strategy
- Read-heavy workload optimization
- Lock-free reads where possible
- Write operations use exclusive locks
- No global state (except SQLite context)

### Concurrent Access Patterns
- Multiple readers: ✅ Fully supported
- Single writer: ✅ Supported with locking
- Concurrent writes: ❌ Serialized by SQLite

## Memory Management

### Allocation Strategy
- Stack allocation for small vectors (<128 dims)
- Heap allocation for large vectors
- Memory pooling for frequent allocations
- Zero-copy where possible

### Memory Budget
- Configurable per-index limits
- LRU eviction policy
- Automatic unload under pressure
- OS page cache for mmap files

### Memory Layout
```
Vector: 24 bytes (header) + data
  - 8 bytes: discriminant + padding
  - 8 bytes: length
  - 8 bytes: pointer to data

HNSW Node: 48 bytes + connections
  - 8 bytes: node ID
  - 8 bytes: layer
  - 8 bytes: vector reference
  - 24 bytes: metadata
  - N * 8 bytes: neighbor IDs
```

## Performance Characteristics

### Latency (p50/p95/p99)
- **Flat Search (10k vectors)**: 2ms / 3ms / 5ms
- **HNSW Search (100k vectors)**: 0.5ms / 1ms / 2ms
- **Distance Computation (768d)**: 5µs / 8µs / 12µs
- **Index Build (100k vectors)**: 45s / 60s / 90s

### Throughput
- **Queries per second**: 2000+ (HNSW)
- **Inserts per second**: 1000+ (batch)
- **Memory bandwidth**: Limited by SIMD width

### Scalability
- **Vectors**: Tested up to 1M vectors
- **Dimensions**: Tested up to 2048 dimensions
- **Memory**: Linear with dataset size
- **Query time**: Logarithmic with HNSW

## Build Profiles

### Debug
- Optimizations: None
- Size: ~2MB
- Build time: 3s incremental
- Use: Development

### Release
- Optimizations: Full (opt-level=3)
- LTO: Enabled
- Size: 357KB (stripped)
- Build time: 25s full
- Use: Production

### Release-Small
- Optimizations: Size (opt-level=z)
- Strip: Enabled
- Size: ~250KB
- Use: Mobile/embedded

## Platform Support

### Tier 1 (Tested)
- macOS (ARM64, x86_64)
- Linux (x86_64, ARM64)

### Tier 2 (Untested)
- iOS (ARM64)
- Android (ARM64, ARMv7)
- Windows (x86_64)

### Tier 3 (Experimental)
- WebAssembly
- Embedded Linux (ARMv7)

## Future Enhancements

### Short Term
- [ ] Disk-based HNSW for datasets > memory
- [ ] GPU acceleration for distance computation
- [ ] Compressed graph storage
- [ ] Incremental index updates

### Long Term
- [ ] Distributed index across multiple nodes
- [ ] Learned indexes using neural networks
- [ ] Automatic parameter tuning
- [ ] Query optimization hints

## References

- [HNSW Paper](https://arxiv.org/abs/1603.09320)
- [Product Quantization](https://hal.inria.fr/inria-00514462v2/document)
- [SQLite Extension API](https://www.sqlite.org/loadext.html)
- [SIMD Optimization](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/)
