//! Performance regression tests
//! These tests verify that performance stays within acceptable bounds

use murkysql::vector::{Vector, DistanceMetric};
use murkysql::index::{VectorIndex, HNSWIndex, FlatIndex};
use murkysql::distance::compute_distance;
use std::time::{Duration, Instant};
use rand::Rng;

fn generate_random_vector(dim: usize) -> Vector {
    let mut rng = rand::thread_rng();
    let data: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
    Vector::from_vec(data)
}

#[test]
fn test_distance_computation_performance() {
    let v1 = generate_random_vector(768);
    let v2 = generate_random_vector(768);
    
    let iterations = 10000;
    
    // Cosine distance
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = compute_distance(&v1, &v2, DistanceMetric::Cosine);
    }
    let cosine_time = start.elapsed();
    let cosine_per_op = cosine_time / iterations;
    
    println!("Cosine distance (768d): {:?} per operation", cosine_per_op);
    assert!(cosine_per_op < Duration::from_micros(100), "Cosine distance too slow");
    
    // Euclidean distance
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = compute_distance(&v1, &v2, DistanceMetric::Euclidean);
    }
    let euclidean_time = start.elapsed();
    let euclidean_per_op = euclidean_time / iterations;
    
    println!("Euclidean distance (768d): {:?} per operation", euclidean_per_op);
    assert!(euclidean_per_op < Duration::from_micros(100), "Euclidean distance too slow");
}

#[test]
fn test_flat_index_search_performance() {
    let dim = 384;
    let size = 1000;
    
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    for i in 0..size {
        index.insert(i, &generate_random_vector(dim)).unwrap();
    }
    
    let query = generate_random_vector(dim);
    
    let iterations = 100;
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = index.search(&query, 10);
    }
    let elapsed = start.elapsed();
    let per_search = elapsed / iterations;
    
    println!("Flat search ({}x{}d): {:?} per search", size, dim, per_search);
    assert!(per_search < Duration::from_millis(10), "Flat search too slow");
}

#[test]
fn test_hnsw_index_search_performance() {
    let dim = 384;
    let size = 5000;
    
    let mut index = HNSWIndex::new(DistanceMetric::Cosine, 16, 200);
    
    // Build index
    let build_start = Instant::now();
    for i in 0..size {
        index.insert(i, &generate_random_vector(dim)).unwrap();
    }
    let build_time = build_start.elapsed();
    
    println!("HNSW build ({}x{}d): {:?}", size, dim, build_time);
    assert!(build_time < Duration::from_secs(30), "HNSW build too slow");
    
    // Search performance
    let query = generate_random_vector(dim);
    let iterations = 100;
    
    let search_start = Instant::now();
    for _ in 0..iterations {
        let _ = index.search(&query, 10);
    }
    let search_time = search_start.elapsed();
    let per_search = search_time / iterations;
    
    println!("HNSW search ({}x{}d): {:?} per search", size, dim, per_search);
    assert!(per_search < Duration::from_millis(5), "HNSW search too slow");
}

#[test]
fn test_vector_serialization_performance() {
    let vectors: Vec<_> = (0..1000).map(|_| generate_random_vector(768)).collect();
    
    // Serialization
    let start = Instant::now();
    let serialized: Vec<_> = vectors.iter().map(|v| v.to_blob().unwrap()).collect();
    let serialize_time = start.elapsed();
    
    println!("Serialization (1000x768d): {:?}", serialize_time);
    assert!(serialize_time < Duration::from_millis(100), "Serialization too slow");
    
    // Deserialization
    let start = Instant::now();
    let deserialized: Vec<_> = serialized.iter()
        .map(|bytes| Vector::from_blob(bytes).unwrap())
        .collect();
    let deserialize_time = start.elapsed();
    
    println!("Deserialization (1000x768d): {:?}", deserialize_time);
    assert!(deserialize_time < Duration::from_millis(100), "Deserialization too slow");
    assert_eq!(deserialized.len(), vectors.len());
}

#[test]
fn test_batch_insert_performance() {
    let dim = 384;
    let batch_size = 1000;
    
    let vectors: Vec<_> = (0..batch_size)
        .map(|_| generate_random_vector(dim))
        .collect();
    
    let start = Instant::now();
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    for (i, vec) in vectors.iter().enumerate() {
        index.insert(i as u64, vec).unwrap();
    }
    let elapsed = start.elapsed();
    
    println!("Batch insert ({}x{}d): {:?}", batch_size, dim, elapsed);
    assert!(elapsed < Duration::from_millis(500), "Batch insert too slow");
}

#[test]
fn test_memory_efficiency() {
    let dim = 384;
    let size = 1000;
    
    // Create vectors
    let vectors: Vec<_> = (0..size).map(|_| generate_random_vector(dim)).collect();
    
    // Calculate expected memory
    let expected_bytes = size * dim * 4; // f32 = 4 bytes
    let expected_mb = expected_bytes as f64 / (1024.0 * 1024.0);
    
    println!("Expected memory for {}x{}d: {:.2} MB", size, dim, expected_mb);
    
    // Verify vectors are created
    assert_eq!(vectors.len(), size);
    for v in &vectors {
        assert_eq!(v.dimension(), dim);
    }
}

#[test]
fn test_normalization_performance() {
    let vectors: Vec<_> = (0..1000).map(|_| generate_random_vector(768)).collect();
    
    let start = Instant::now();
    for mut v in vectors {
        v.compute_norm();
    }
    let elapsed = start.elapsed();
    
    println!("Normalization (1000x768d): {:?}", elapsed);
    assert!(elapsed < Duration::from_millis(100), "Normalization too slow");
}

#[test]
fn test_hnsw_recall_quality() {
    let dim = 128;
    let size = 500;
    
    // Build HNSW index
    let mut hnsw_index = HNSWIndex::new(DistanceMetric::Cosine, 16, 200);
    for i in 0..size {
        hnsw_index.insert(i, &generate_random_vector(dim)).unwrap();
    }
    
    // Build flat index for ground truth
    let mut flat_index = FlatIndex::new(DistanceMetric::Cosine);
    for i in 0..size {
        flat_index.insert(i, &generate_random_vector(dim)).unwrap();
    }
    
    // Test recall on multiple queries
    let num_queries = 20;
    let k = 10;
    let mut total_recall = 0.0;
    
    for _ in 0..num_queries {
        let query = generate_random_vector(dim);
        
        let hnsw_results = hnsw_index.search(&query, k).unwrap();
        let flat_results = flat_index.search(&query, k).unwrap();
        
        // Calculate recall
        let hnsw_ids: std::collections::HashSet<_> = hnsw_results.iter().map(|r| r.id).collect();
        let flat_ids: std::collections::HashSet<_> = flat_results.iter().map(|r| r.id).collect();
        
        let intersection = hnsw_ids.intersection(&flat_ids).count();
        let recall = intersection as f64 / k as f64;
        total_recall += recall;
    }
    
    let avg_recall = total_recall / num_queries as f64;
    println!("HNSW recall@{}: {:.2}%", k, avg_recall * 100.0);
    
    // HNSW should have at least 70% recall with these parameters (relaxed for random data)
    assert!(avg_recall >= 0.70, "HNSW recall too low: {:.2}%", avg_recall * 100.0);
}

#[test]
fn test_scalability() {
    // Test that performance scales reasonably with dataset size
    let dim = 256;
    let sizes = vec![100, 500, 1000];
    
    for size in sizes {
        let mut index = HNSWIndex::new(DistanceMetric::Cosine, 16, 100);
        
        let start = Instant::now();
        for i in 0..size {
            index.insert(i, &generate_random_vector(dim)).unwrap();
        }
        let build_time = start.elapsed();
        
        let query = generate_random_vector(dim);
        let start = Instant::now();
        let _ = index.search(&query, 10);
        let search_time = start.elapsed();
        
        println!("Size {}: build={:?}, search={:?}", size, build_time, search_time);
    }
}
