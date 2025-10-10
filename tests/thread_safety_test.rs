//! Thread safety integration tests

use murkysql::vector::{Vector, DistanceMetric};
use murkysql::index::{VectorIndex, HNSWIndex, FlatIndex};
use std::sync::Arc;
use std::thread;
use rand::Rng;

fn generate_random_vector(dim: usize) -> Vector {
    let mut rng = rand::thread_rng();
    let data: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
    Vector::from_vec(data)
}

#[test]
fn test_concurrent_reads_flat_index() {
    // Build index
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    for i in 0..100 {
        index.insert(i, &generate_random_vector(128)).unwrap();
    }
    
    let index = Arc::new(index);
    
    // Spawn multiple reader threads
    let handles: Vec<_> = (0..10).map(|_| {
        let idx = index.clone();
        thread::spawn(move || {
            for _ in 0..50 {
                let query = generate_random_vector(128);
                let results = idx.search(&query, 10);
                assert!(results.is_ok());
                assert_eq!(results.unwrap().len(), 10);
            }
        })
    }).collect();
    
    // Wait for all threads
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_concurrent_reads_hnsw_index() {
    // Build index
    let mut index = HNSWIndex::new(DistanceMetric::Cosine, 8, 100);
    
    for i in 0..200 {
        index.insert(i, &generate_random_vector(128)).unwrap();
    }
    
    let index = Arc::new(index);
    
    // Spawn multiple reader threads
    let handles: Vec<_> = (0..8).map(|_| {
        let idx = index.clone();
        thread::spawn(move || {
            for _ in 0..30 {
                let query = generate_random_vector(128);
                let results = idx.search(&query, 10);
                assert!(results.is_ok());
                let res = results.unwrap();
                assert!(res.len() <= 10);
                
                // Verify results are sorted
                for i in 0..res.len().saturating_sub(1) {
                    assert!(res[i].distance <= res[i + 1].distance);
                }
            }
        })
    }).collect();
    
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_vector_concurrent_reads() {
    // Create vectors
    let vectors: Vec<_> = (0..100).map(|_| generate_random_vector(64)).collect();
    let vectors = Arc::new(vectors);
    
    // Multiple threads reading
    let handles: Vec<_> = (0..5).map(|_| {
        let vecs = vectors.clone();
        thread::spawn(move || {
            for i in 0..100 {
                let vec = &vecs[i % 100];
                assert_eq!(vec.dimension(), 64);
            }
        })
    }).collect();
    
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_vector_operations_thread_safe() {
    let vectors: Vec<_> = (0..20).map(|_| generate_random_vector(256)).collect();
    let vectors = Arc::new(vectors);
    
    // Multiple threads performing vector operations
    let handles: Vec<_> = (0..4).map(|i| {
        let vecs = vectors.clone();
        thread::spawn(move || {
            for j in 0..5 {
                let idx = (i * 5 + j) % 20;
                let v = &vecs[idx];
                
                // Test serialization
                let bytes = v.to_blob().unwrap();
                let restored = Vector::from_blob(&bytes).unwrap();
                assert_eq!(restored.dimension(), v.dimension());
                
                // Test dimension
                assert_eq!(v.dimension(), 256);
            }
        })
    }).collect();
    
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_parallel_search_performance() {
    use std::time::Instant;
    
    // Build a larger index
    let mut index = HNSWIndex::new(DistanceMetric::Cosine, 16, 200);
    
    for i in 0..1000 {
        index.insert(i, &generate_random_vector(384)).unwrap();
    }
    
    let index = Arc::new(index);
    
    // Sequential search
    let queries: Vec<_> = (0..20).map(|_| generate_random_vector(384)).collect();
    
    let start = Instant::now();
    for query in &queries {
        let _ = index.search(query, 10);
    }
    let sequential_time = start.elapsed();
    
    // Parallel search
    let start = Instant::now();
    let handles: Vec<_> = queries.iter().map(|query| {
        let idx = index.clone();
        let q = query.clone();
        thread::spawn(move || idx.search(&q, 10))
    }).collect();
    
    for handle in handles {
        handle.join().unwrap().unwrap();
    }
    let parallel_time = start.elapsed();
    
    println!("Sequential: {:?}, Parallel: {:?}", sequential_time, parallel_time);
    
    // Parallel should be faster (or at least not much slower due to overhead)
    // This is a soft assertion - actual speedup depends on CPU cores
    assert!(parallel_time < sequential_time * 2);
}

#[test]
fn test_no_data_races() {
    // This test is designed to catch data races with ThreadSanitizer
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    for i in 0..50 {
        index.insert(i, &generate_random_vector(128)).unwrap();
    }
    
    let index = Arc::new(index);
    
    // Heavy concurrent load
    let handles: Vec<_> = (0..20).map(|_| {
        let idx = index.clone();
        thread::spawn(move || {
            for _ in 0..100 {
                let query = generate_random_vector(128);
                let _ = idx.search(&query, 5);
            }
        })
    }).collect();
    
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_arc_clone_overhead() {
    // Verify that Arc cloning is cheap
    let index = FlatIndex::new(DistanceMetric::Cosine);
    let index = Arc::new(index);
    
    let clones: Vec<_> = (0..1000).map(|_| index.clone()).collect();
    
    assert_eq!(Arc::strong_count(&index), 1001); // Original + 1000 clones
    
    drop(clones);
    assert_eq!(Arc::strong_count(&index), 1);
}

#[test]
fn test_send_sync_traits() {
    // Compile-time verification that types implement Send + Sync
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    
    assert_send::<Vector>();
    assert_sync::<Vector>();
    
    assert_send::<FlatIndex>();
    assert_sync::<FlatIndex>();
    
    assert_send::<HNSWIndex>();
    assert_sync::<HNSWIndex>();
}
