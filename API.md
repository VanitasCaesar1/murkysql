# API Reference

## SQL Functions

### murkysql_version()

Returns the version of the murkysql extension.

**Syntax:**
```sql
SELECT murkysql_version();
```

**Returns:** `TEXT` - Version string (e.g., "0.1.0")

**Example:**
```sql
SELECT murkysql_version();
-- Output: "0.1.0"
```

---

### murkysql_distance(vec1, vec2, metric)

Computes the distance between two vectors using the specified metric.

**Syntax:**
```sql
SELECT murkysql_distance(vec1, vec2, metric);
```

**Parameters:**
- `vec1` (BLOB): First vector as binary data
- `vec2` (BLOB): Second vector as binary data
- `metric` (TEXT): Distance metric - 'cosine', 'euclidean', 'dot', or 'manhattan'

**Returns:** `REAL` - Distance value

**Example:**
```sql
SELECT murkysql_distance(
    X'3F8000003F000000',  -- [1.0, 0.5]
    X'3F0000003F800000',  -- [0.5, 1.0]
    'cosine'
);
-- Output: 0.05572809
```

---

### murkysql_similarity(vec1, vec2)

Computes the cosine similarity between two vectors (1 - cosine_distance).

**Syntax:**
```sql
SELECT murkysql_similarity(vec1, vec2);
```

**Parameters:**
- `vec1` (BLOB): First vector as binary data
- `vec2` (BLOB): Second vector as binary data

**Returns:** `REAL` - Similarity score (0 to 1, higher is more similar)

**Example:**
```sql
SELECT murkysql_similarity(
    X'3F8000003F000000',  -- [1.0, 0.5]
    X'3F8000003F000000'   -- [1.0, 0.5]
);
-- Output: 1.0 (identical vectors)
```

---

### murkysql_normalize(vec)

Normalizes a vector to unit length.

**Syntax:**
```sql
SELECT murkysql_normalize(vec);
```

**Parameters:**
- `vec` (BLOB): Vector as binary data

**Returns:** `BLOB` - Normalized vector

**Example:**
```sql
SELECT murkysql_normalize(X'400000004040000040800000');
-- Returns normalized version of [2.0, 3.0, 4.0]
```

---

### murkysql_quantize(vec, bits)

Quantizes a vector to the specified bit precision.

**Syntax:**
```sql
SELECT murkysql_quantize(vec, bits);
```

**Parameters:**
- `vec` (BLOB): Vector as binary data
- `bits` (INTEGER): Target bit precision (8, 16, or 32)

**Returns:** `BLOB` - Quantized vector

**Example:**
```sql
-- Quantize to 8-bit integers
SELECT murkysql_quantize(vec, 8);

-- Quantize to 16-bit floats
SELECT murkysql_quantize(vec, 16);
```

---

## Virtual Table

### CREATE VIRTUAL TABLE

Creates a virtual table for vector storage with automatic indexing.

**Syntax:**
```sql
CREATE VIRTUAL TABLE table_name USING murkysql(
    dimension=N,
    index_type='flat|hnsw',
    [m=16],
    [ef_construction=200],
    [ef_search=50]
);
```

**Parameters:**
- `dimension` (required): Vector dimension
- `index_type` (required): 'flat' for exact search, 'hnsw' for approximate
- `m` (optional): HNSW max connections per node (default: 16)
- `ef_construction` (optional): HNSW build quality (default: 200)
- `ef_search` (optional): HNSW search quality (default: 50)

**Example:**
```sql
-- Create table with HNSW index
CREATE VIRTUAL TABLE embeddings USING murkysql(
    dimension=384,
    index_type='hnsw',
    m=16,
    ef_construction=200,
    ef_search=50
);
```

---

### INSERT

Inserts vectors into the virtual table.

**Syntax:**
```sql
INSERT INTO table_name (id, vector) VALUES (id, vec);
```

**Example:**
```sql
INSERT INTO embeddings (id, vector) 
VALUES (1, X'3F8000003F000000...');
```

---

### SELECT (K-NN Search)

Performs k-nearest neighbor search.

**Syntax:**
```sql
SELECT id, distance 
FROM table_name 
WHERE vector MATCH query_vector 
ORDER BY distance 
LIMIT k;
```

**Example:**
```sql
-- Find 10 nearest neighbors
SELECT id, murkysql_distance(vector, ?, 'cosine') as distance
FROM embeddings
ORDER BY distance
LIMIT 10;
```

---

## Rust API

### Vector

```rust
use murkysql::vector::{Vector, VectorData};

// Create vector
let data = vec![1.0, 2.0, 3.0];
let vec = Vector::new(VectorData::F32(data));

// From slice
let vec = Vector::from_slice(&[1.0, 2.0, 3.0]);

// Normalize
let mut vec = Vector::from_slice(&[3.0, 4.0]);
vec.normalize();
assert!((vec.norm() - 1.0).abs() < 1e-5);

// Quantize
let vec_i8 = vec.quantize_i8();
let vec_f16 = vec.quantize_f16();
let vec_binary = vec.binarize();

// Serialize
let bytes = vec.to_bytes();
let restored = Vector::from_bytes(&bytes)?;

// Dimension
let dim = vec.dim();
```

---

### Distance Functions

```rust
use murkysql::distance::{
    cosine_distance,
    euclidean_distance,
    dot_product,
    manhattan_distance,
};

let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
let v2 = Vector::from_slice(&[0.0, 1.0, 0.0]);

let dist = cosine_distance(&v1, &v2);
let dist = euclidean_distance(&v1, &v2);
let dist = dot_product(&v1, &v2);
let dist = manhattan_distance(&v1, &v2);
```

---

### Flat Index

```rust
use murkysql::index::{VectorIndex, FlatIndex};
use murkysql::storage::VectorStorage;

// Create storage
let mut storage = VectorStorage::new();
storage.insert(1, vec1);
storage.insert(2, vec2);

// Create index
let index = FlatIndex::new(storage);

// Search
let query = Vector::from_slice(&[1.0, 0.0, 0.0]);
let results = index.search(&query, 10)?;

for (id, distance) in results {
    println!("ID: {}, Distance: {}", id, distance);
}
```

---

### HNSW Index

```rust
use murkysql::index::{VectorIndex, HNSWIndex, HNSWConfig};
use murkysql::storage::VectorStorage;

// Create storage
let mut storage = VectorStorage::new();
for i in 0..1000 {
    storage.insert(i, generate_vector());
}

// Configure HNSW
let config = HNSWConfig {
    m: 16,
    ef_construction: 200,
    ef_search: 50,
    ml: 1.0 / (16.0_f32).ln(),
};

// Create and build index
let mut index = HNSWIndex::new(storage, config);
for i in 0..1000 {
    index.insert(i)?;
}

// Search
let query = generate_vector();
let results = index.search(&query, 10)?;
```

---

### Lazy Index

```rust
use murkysql::index::{LazyIndex, LazyIndexConfig};

// Configure lazy loading
let config = LazyIndexConfig {
    memory_budget: 100 * 1024 * 1024, // 100MB
    cache_size: 10,
};

// Create lazy index
let index = LazyIndex::new(config);

// Automatic load/unload on access
let results = index.search(&query, 10)?;
```

---

### Product Quantization

```rust
use murkysql::quantization::ProductQuantizer;

// Train quantizer
let training_data: Vec<Vector> = load_training_data();
let pq = ProductQuantizer::train(&training_data, 8, 256)?;

// Encode vectors
let encoded = pq.encode(&vector);

// Compute distance
let distance = pq.asymmetric_distance(&query, &encoded);
```

---

### Storage

```rust
use murkysql::storage::{VectorStorage, MmapStorage};

// In-memory storage
let mut storage = VectorStorage::new();
storage.insert(1, vec1);
let vec = storage.get(1).unwrap();
storage.remove(1);

// Memory-mapped storage
let storage = MmapStorage::new("vectors.bin")?;
```

---

## Type Definitions

### VectorData

```rust
pub enum VectorData {
    F32(Vec<f32>),      // Full precision
    F16(Vec<f16>),      // Half precision
    I8(Vec<i8>),        // 8-bit quantized
    Binary(Vec<u8>),    // Binary (1-bit per dim)
}
```

### DistanceMetric

```rust
pub enum DistanceMetric {
    Cosine,      // 1 - (a·b)/(||a|| ||b||)
    Euclidean,   // sqrt(Σ(ai - bi)²)
    DotProduct,  // Σ(ai * bi)
    Manhattan,   // Σ|ai - bi|
}
```

### HNSWConfig

```rust
pub struct HNSWConfig {
    pub m: usize,                // Max connections per node
    pub ef_construction: usize,  // Build quality
    pub ef_search: usize,        // Search quality
    pub ml: f32,                 // Layer selection multiplier
}
```

### SearchResult

```rust
pub type SearchResult = Vec<(i64, f32)>;  // (id, distance)
```

---

## Error Handling

### Error Types

```rust
pub enum MurkysqlError {
    InvalidDimension,
    InvalidVector,
    IndexNotBuilt,
    StorageError,
    SerializationError,
    InvalidParameter,
}
```

### Error Handling

```rust
use murkysql::error::Result;

fn search_vectors() -> Result<Vec<(i64, f32)>> {
    let index = build_index()?;
    let results = index.search(&query, 10)?;
    Ok(results)
}

// Handle errors
match search_vectors() {
    Ok(results) => println!("Found {} results", results.len()),
    Err(e) => eprintln!("Error: {}", e),
}
```

---

## Performance Tips

### 1. Batch Operations

```rust
// Bad: Individual inserts
for (id, vec) in vectors {
    storage.insert(id, vec);
}

// Good: Batch insert
storage.batch_insert(vectors);
```

### 2. Normalize Once

```rust
// Bad: Normalize on every search
let results = index.search(&query, 10);

// Good: Normalize once, reuse
let mut query = get_query();
query.normalize();
for _ in 0..100 {
    let results = index.search(&query, 10);
}
```

### 3. Use Appropriate Index

```rust
// Small dataset: Use flat index
if dataset_size < 1000 {
    let index = FlatIndex::new(storage);
}

// Large dataset: Use HNSW
else {
    let index = HNSWIndex::new(storage, config);
}
```

### 4. Tune HNSW Parameters

```rust
// Fast build, lower recall
let config = HNSWConfig {
    m: 8,
    ef_construction: 100,
    ef_search: 30,
    ml: 1.0 / 8.0_f32.ln(),
};

// High recall, slower build
let config = HNSWConfig {
    m: 32,
    ef_construction: 400,
    ef_search: 100,
    ml: 1.0 / 32.0_f32.ln(),
};
```

---

## Examples

See the `examples/` directory for complete examples:

- `simple.rs` - Basic usage
- `semantic_search.rs` - Text search with embeddings
- `image_similarity.rs` - Image similarity search
- `recommendation_system.rs` - Product recommendations

---

## Thread Safety

All public APIs are thread-safe for concurrent reads. See `THREAD_SAFETY.md` for details.

---

## Version History

- **0.1.0** - Initial release
  - HNSW and Flat indexes
  - Multiple distance metrics
  - Product quantization
  - Memory-mapped storage
  - Lazy loading
  - SQLite integration
