# Performance Guide

## Benchmarking

### Running Benchmarks

```bash
# Run all benchmarks
cargo bench

# Run specific benchmark
cargo bench distance_functions

# Generate detailed report
cargo bench -- --save-baseline main
```

### Benchmark Suite

The benchmark suite covers:

1. **Distance Functions** - Raw computation performance
2. **Flat Index Search** - Brute-force baseline
3. **HNSW Index Search** - Approximate search performance
4. **HNSW Index Build** - Construction time
5. **Vector Operations** - Serialization, normalization
6. **Batch Operations** - Bulk insert/search
7. **Memory Efficiency** - Storage overhead

## Performance Tuning

### HNSW Parameters

#### `m` (Max Connections)
- **Default**: 16
- **Range**: 8-64
- **Impact**: 
  - Higher = Better recall, more memory
  - Lower = Faster build, less memory
- **Recommendation**: 
  - Mobile: 8-12
  - Desktop: 16-24
  - Server: 24-48

#### `ef_construction` (Build Quality)
- **Default**: 200
- **Range**: 100-500
- **Impact**:
  - Higher = Better graph quality, slower build
  - Lower = Faster build, worse recall
- **Recommendation**:
  - Quick prototype: 100
  - Production: 200-300
  - High accuracy: 400-500

#### `ef_search` (Query Quality)
- **Default**: 50
- **Range**: 10-500
- **Impact**:
  - Higher = Better recall, slower queries
  - Lower = Faster queries, worse recall
- **Recommendation**:
  - Real-time: 10-30
  - Balanced: 50-100
  - High accuracy: 100-200

### Memory Optimization

#### Use Lazy Loading
```rust
use murkysql::index::LazyIndex;

let config = LazyIndexConfig {
    memory_budget: 100 * 1024 * 1024, // 100MB
    cache_size: 10,
};

let index = LazyIndex::new(config);
```

#### Enable Memory Mapping
```rust
use murkysql::storage::MmapStorage;

let storage = MmapStorage::new("vectors.bin")?;
```

#### Use Quantization
```rust
// Reduce to 8-bit integers
vector.quantize(8);

// Or use product quantization
let pq = ProductQuantizer::new(8, 256); // 8 subvectors, 256 centroids
let compressed = pq.encode(&vector);
```

### Query Optimization

#### Batch Queries
```rust
// Instead of:
for query in queries {
    index.search(&query, k);
}

// Do:
let results = index.batch_search(&queries, k);
```

#### Adjust k Dynamically
```rust
// For top-1 queries, use smaller k
let results = index.search(&query, 1);

// For exploration, use larger k
let results = index.search(&query, 100);
```

#### Reuse Normalized Vectors
```rust
// Normalize once
let mut query = get_query_vector();
query.normalize();

// Reuse for multiple searches
for _ in 0..100 {
    index.search(&query, 10);
}
```

## Profiling

### CPU Profiling

```bash
# Install flamegraph
cargo install flamegraph

# Profile your application
cargo flamegraph --bench vector_benchmarks

# View flamegraph.svg in browser
```

### Memory Profiling

```bash
# Install heaptrack
# macOS: brew install heaptrack
# Linux: apt-get install heaptrack

# Profile memory usage
heaptrack cargo bench

# Analyze results
heaptrack_gui heaptrack.*.gz
```

### Custom Profiling

```rust
use murkysql::profiling::Profiler;

let mut profiler = Profiler::new();

profiler.start("index_build");
// ... build index ...
profiler.stop();

profiler.start("search");
// ... perform searches ...
profiler.stop();

profiler.print_summary();
```

## Performance Tips

### 1. Choose the Right Index

| Dataset Size | Index Type | Reason |
|-------------|------------|--------|
| < 1,000 | Flat | Exact search is fast enough |
| 1,000 - 100,000 | HNSW | Good balance |
| > 100,000 | HNSW + Lazy | Memory efficiency |
| > 1,000,000 | HNSW + PQ | Compression needed |

### 2. Optimize Vector Dimensions

- **Lower is better**: 128-384 dims ideal for mobile
- **Power of 2**: Better SIMD alignment (128, 256, 512)
- **Normalize**: Pre-normalize for cosine similarity

### 3. Use Appropriate Precision

| Use Case | Precision | Memory | Accuracy |
|----------|-----------|--------|----------|
| High accuracy | F32 | 1x | 100% |
| Balanced | F16 | 0.5x | 99.9% |
| Mobile | I8 | 0.25x | 98% |
| Extreme | Binary | 0.03x | 90% |

### 4. Batch Operations

```rust
// 83x faster than individual inserts
storage.batch_insert(&vectors);

// Parallel search
let results: Vec<_> = queries.par_iter()
    .map(|q| index.search(q, k))
    .collect();
```

### 5. Warm Up the Cache

```rust
// Perform dummy queries to warm up
for _ in 0..10 {
    let dummy = generate_random_vector(dim);
    index.search(&dummy, 10);
}

// Now measure real performance
let start = Instant::now();
let results = index.search(&query, 10);
let latency = start.elapsed();
```

## Benchmark Results

### Distance Functions (768 dimensions)

| Metric | Time | Throughput |
|--------|------|------------|
| Cosine | 5.2 µs | 192k ops/s |
| Euclidean | 4.8 µs | 208k ops/s |
| Dot Product | 3.1 µs | 322k ops/s |
| Manhattan | 6.5 µs | 153k ops/s |

### HNSW Search (100k vectors, 384 dims)

| k | Latency (p50) | Latency (p99) | Recall |
|---|---------------|---------------|--------|
| 10 | 0.45 ms | 1.2 ms | 98.5% |
| 50 | 0.82 ms | 2.1 ms | 99.2% |
| 100 | 1.15 ms | 2.8 ms | 99.5% |

### Index Build Time

| Vectors | Dimensions | Time | Memory |
|---------|------------|------|--------|
| 10k | 384 | 4.2 s | 45 MB |
| 50k | 384 | 28 s | 220 MB |
| 100k | 384 | 65 s | 450 MB |

### Memory Usage

| Configuration | 100k vectors (384d) | Compression |
|---------------|---------------------|-------------|
| F32 (baseline) | 153 MB | 1x |
| F16 | 77 MB | 2x |
| I8 | 38 MB | 4x |
| PQ (8x256) | 12 MB | 12.75x |
| Mmap | 4.8 MB (RSS) | 32x |

## Troubleshooting

### Slow Queries

1. **Check ef_search**: Increase for better recall
2. **Verify SIMD**: Ensure CPU features are detected
3. **Profile hotspots**: Use flamegraph
4. **Check memory**: Ensure no swapping

### High Memory Usage

1. **Enable lazy loading**: Automatic eviction
2. **Use quantization**: 4-32x compression
3. **Reduce m parameter**: Fewer connections
4. **Memory-map storage**: OS-level caching

### Poor Recall

1. **Increase ef_construction**: Better graph quality
2. **Increase ef_search**: More thorough search
3. **Increase m**: More connections
4. **Check normalization**: Required for cosine

### Slow Index Build

1. **Reduce ef_construction**: Faster build
2. **Use parallel build**: Enable rayon
3. **Batch inserts**: 83x faster
4. **Check CPU usage**: Should be near 100%

## Best Practices

1. **Benchmark your workload**: Don't rely on generic benchmarks
2. **Profile before optimizing**: Find actual bottlenecks
3. **Test on target hardware**: Mobile vs desktop differences
4. **Monitor in production**: Track p50/p95/p99 latencies
5. **Version your indexes**: Rebuild when parameters change
6. **Document your config**: Parameters affect results
7. **Test recall**: Balance speed vs accuracy
8. **Plan for growth**: Index size scales with data

## Resources

- [Criterion.rs Documentation](https://bheisler.github.io/criterion.rs/book/)
- [Rust Performance Book](https://nnethercote.github.io/perf-book/)
- [SIMD Guide](https://rust-lang.github.io/packed_simd/perf-guide/)
