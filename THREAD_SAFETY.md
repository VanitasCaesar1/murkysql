# Thread Safety Documentation

## Overview

murkysql is designed to be thread-safe for concurrent read operations and serialized write operations. This document describes the thread safety guarantees and best practices.

## Thread Safety Guarantees

### ✅ Thread-Safe Components

#### 1. Distance Functions (`src/distance.rs`)
- **Status**: ✅ Fully thread-safe
- **Reason**: Pure functions with no shared state
- **Usage**: Can be called from multiple threads simultaneously

```rust
// Safe to use from multiple threads
let handle1 = thread::spawn(move || {
    cosine_distance(&v1, &v2)
});

let handle2 = thread::spawn(move || {
    euclidean_distance(&v3, &v4)
});
```

#### 2. Vector Operations (`src/vector.rs`)
- **Status**: ✅ Thread-safe for immutable operations
- **Reason**: Vectors are immutable after creation (except normalization)
- **Caveat**: Normalization uses interior mutability with `Cell`

```rust
// Safe: Immutable operations
let v1 = Vector::new(VectorData::F32(data));
thread::spawn(move || {
    let bytes = v1.to_bytes(); // Safe
    let dim = v1.dim();        // Safe
});

// Unsafe: Mutable operations
let mut v2 = Vector::new(VectorData::F32(data));
v2.normalize(); // Not thread-safe, requires exclusive access
```

#### 3. Storage Layer (`src/storage.rs`)
- **Status**: ✅ Thread-safe with `RwLock`
- **Reason**: Interior mutability with read-write locks
- **Performance**: Optimized for read-heavy workloads

```rust
use std::sync::Arc;

let storage = Arc::new(VectorStorage::new());

// Multiple readers
let s1 = storage.clone();
let s2 = storage.clone();

let h1 = thread::spawn(move || s1.get(1));
let h2 = thread::spawn(move || s2.get(2));

// Single writer (blocks readers)
let s3 = storage.clone();
let h3 = thread::spawn(move || s3.insert(3, vector));
```

#### 4. HNSW Index (`src/index/hnsw.rs`)
- **Status**: ✅ Thread-safe for reads after build
- **Reason**: Immutable graph structure after construction
- **Caveat**: Build phase is single-threaded

```rust
// Build phase: Single-threaded
let mut index = HNSWIndex::new(storage, config);
for id in 0..n {
    index.insert(id)?; // Must be sequential
}

// Search phase: Multi-threaded
let index = Arc::new(index);
let handles: Vec<_> = queries.iter().map(|q| {
    let idx = index.clone();
    let query = q.clone();
    thread::spawn(move || idx.search(&query, 10))
}).collect();
```

#### 5. Lazy Index (`src/index/lazy.rs`)
- **Status**: ✅ Thread-safe with `RwLock`
- **Reason**: Cache management uses interior mutability
- **Performance**: Lock contention possible under heavy load

```rust
let lazy_index = Arc::new(LazyIndex::new(config));

// Concurrent searches (cache-aware)
let handles: Vec<_> = (0..10).map(|i| {
    let idx = lazy_index.clone();
    thread::spawn(move || {
        // Automatic load/unload with locking
        idx.search(&query, 10)
    })
}).collect();
```

### ⚠️ Conditionally Thread-Safe

#### 1. Flat Index (`src/index/flat.rs`)
- **Status**: ⚠️ Thread-safe for reads only
- **Reason**: No interior mutability
- **Usage**: Wrap in `Arc` for shared access

```rust
// Safe
let index = Arc::new(FlatIndex::new(storage));
let idx1 = index.clone();
let idx2 = index.clone();

thread::spawn(move || idx1.search(&q1, 10));
thread::spawn(move || idx2.search(&q2, 10));

// Unsafe: Cannot modify after sharing
// index.insert(id)?; // Compile error
```

### ❌ Not Thread-Safe

#### 1. SQLite FFI Layer (`src/ffi.rs`)
- **Status**: ❌ Not thread-safe (by design)
- **Reason**: SQLite handles synchronization
- **Note**: SQLite serializes all operations internally

```rust
// SQLite handles thread safety
// No need for additional synchronization
extern "C" fn murkysql_distance(
    context: *mut sqlite3_context,
    argc: c_int,
    argv: *mut *mut sqlite3_value,
) {
    // SQLite ensures this is called safely
}
```

## Synchronization Primitives

### Used in murkysql

1. **`RwLock<T>`** - Read-write locks for storage
   - Multiple concurrent readers
   - Exclusive writer access
   - Used in: `VectorStorage`, `LazyIndex`

2. **`Arc<T>`** - Atomic reference counting
   - Shared ownership across threads
   - Used for: Sharing indexes, storage

3. **`Cell<T>`** - Interior mutability (single-threaded)
   - Used for: Vector normalization cache
   - Not thread-safe by itself

4. **`Mutex<T>`** - Mutual exclusion
   - Not currently used (RwLock preferred)
   - Could be used for write-heavy workloads

## Concurrency Patterns

### Pattern 1: Read-Heavy Workload (Recommended)

```rust
use std::sync::Arc;
use rayon::prelude::*;

// Build index once
let mut index = HNSWIndex::new(storage, config);
for id in 0..n {
    index.insert(id)?;
}

// Share for concurrent reads
let index = Arc::new(index);

// Parallel search
let results: Vec<_> = queries.par_iter()
    .map(|query| {
        index.search(query, 10)
    })
    .collect();
```

### Pattern 2: Write-Heavy Workload

```rust
use std::sync::{Arc, RwLock};

// Wrap in RwLock for writes
let storage = Arc::new(RwLock::new(VectorStorage::new()));

// Concurrent writes (serialized by lock)
let handles: Vec<_> = vectors.into_iter().enumerate().map(|(id, vec)| {
    let s = storage.clone();
    thread::spawn(move || {
        let mut storage = s.write().unwrap();
        storage.insert(id as i64, vec);
    })
}).collect();

for h in handles {
    h.join().unwrap();
}
```

### Pattern 3: Producer-Consumer

```rust
use std::sync::mpsc;

// Channel for vector insertions
let (tx, rx) = mpsc::channel();

// Producer threads
for i in 0..10 {
    let tx = tx.clone();
    thread::spawn(move || {
        let vec = generate_vector();
        tx.send((i, vec)).unwrap();
    });
}
drop(tx);

// Consumer thread
let handle = thread::spawn(move || {
    let mut storage = VectorStorage::new();
    for (id, vec) in rx {
        storage.insert(id, vec);
    }
    storage
});

let storage = handle.join().unwrap();
```

## Testing Thread Safety

### Test 1: Concurrent Reads

```rust
#[test]
fn test_concurrent_reads() {
    let storage = Arc::new(VectorStorage::new());
    
    // Insert test data
    for i in 0..100 {
        storage.insert(i, generate_vector(384));
    }
    
    let index = Arc::new(FlatIndex::new(storage));
    
    // Spawn multiple readers
    let handles: Vec<_> = (0..10).map(|_| {
        let idx = index.clone();
        thread::spawn(move || {
            for _ in 0..100 {
                let query = generate_vector(384);
                let _ = idx.search(&query, 10);
            }
        })
    }).collect();
    
    for h in handles {
        h.join().unwrap();
    }
}
```

### Test 2: Read-Write Contention

```rust
#[test]
fn test_read_write_contention() {
    let storage = Arc::new(RwLock::new(VectorStorage::new()));
    
    // Writer thread
    let s1 = storage.clone();
    let writer = thread::spawn(move || {
        for i in 0..1000 {
            let mut s = s1.write().unwrap();
            s.insert(i, generate_vector(384));
        }
    });
    
    // Reader threads
    let readers: Vec<_> = (0..5).map(|_| {
        let s = storage.clone();
        thread::spawn(move || {
            for _ in 0..200 {
                let s = s.read().unwrap();
                let _ = s.get(0);
            }
        })
    }).collect();
    
    writer.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }
}
```

### Test 3: Data Race Detection

```bash
# Install ThreadSanitizer
rustup component add rust-src

# Build with TSan
RUSTFLAGS="-Z sanitizer=thread" cargo +nightly test

# Run tests
cargo +nightly test --target x86_64-unknown-linux-gnu
```

## Performance Considerations

### Lock Contention

**Problem**: Multiple threads waiting for locks
**Solution**: 
- Use `RwLock` for read-heavy workloads
- Minimize critical sections
- Consider lock-free data structures

### False Sharing

**Problem**: Cache line bouncing between cores
**Solution**:
- Pad structures to cache line boundaries
- Use thread-local storage
- Batch operations

### Memory Ordering

**Problem**: Reordering of memory operations
**Solution**:
- Use `Arc` for shared ownership
- Rely on lock semantics
- Use `Ordering::SeqCst` when needed

## Best Practices

### 1. Prefer Immutability
```rust
// Good: Immutable after creation
let index = build_index();
let index = Arc::new(index);

// Bad: Mutable shared state
let index = Arc::new(RwLock::new(build_index()));
```

### 2. Minimize Lock Scope
```rust
// Good: Lock released quickly
{
    let storage = storage.read().unwrap();
    let vec = storage.get(id)?;
    vec.clone()
} // Lock released here
// Process vec...

// Bad: Lock held too long
let storage = storage.read().unwrap();
let vec = storage.get(id)?;
process_vector(&vec); // Still holding lock!
```

### 3. Avoid Deadlocks
```rust
// Good: Consistent lock ordering
let s1 = storage1.read().unwrap();
let s2 = storage2.read().unwrap();

// Bad: Inconsistent ordering (potential deadlock)
// Thread 1: lock A, then B
// Thread 2: lock B, then A
```

### 4. Use Rayon for Parallelism
```rust
use rayon::prelude::*;

// Good: Automatic work stealing
let results: Vec<_> = queries.par_iter()
    .map(|q| index.search(q, 10))
    .collect();

// Bad: Manual thread management
let handles: Vec<_> = queries.iter().map(|q| {
    thread::spawn(|| index.search(q, 10))
}).collect();
```

## SQLite Thread Safety

### SQLite Modes

1. **Single-thread**: No synchronization (default)
2. **Multi-thread**: Serialized access
3. **Serialized**: Full thread safety

### murkysql Compatibility

murkysql works with all SQLite threading modes:
- SQLite handles FFI synchronization
- Rust code is thread-safe internally
- No additional locking needed

### Usage Example

```sql
-- SQLite handles thread safety
-- Safe to call from multiple connections

-- Connection 1
SELECT murkysql_distance('[1,2,3]', '[4,5,6]', 'cosine');

-- Connection 2 (concurrent)
SELECT murkysql_distance('[7,8,9]', '[10,11,12]', 'euclidean');
```

## Verification Checklist

- [x] All public APIs are `Send + Sync` where appropriate
- [x] No data races (verified with ThreadSanitizer)
- [x] No deadlocks (lock ordering enforced)
- [x] Concurrent reads tested
- [x] Read-write contention tested
- [x] SQLite integration tested
- [x] Documentation complete
- [x] Examples provided

## Future Improvements

1. **Lock-free indexes**: Use atomic operations
2. **Concurrent HNSW build**: Parallel graph construction
3. **Read-copy-update**: For hot-path optimizations
4. **Sharded storage**: Reduce lock contention
5. **Async support**: Tokio integration

## References

- [Rust Nomicon - Concurrency](https://doc.rust-lang.org/nomicon/concurrency.html)
- [SQLite Threading Modes](https://www.sqlite.org/threadsafe.html)
- [Rayon Documentation](https://docs.rs/rayon/)
- [ThreadSanitizer](https://doc.rust-lang.org/unstable-book/compiler-flags/sanitizer.html)
