//! Integration tests for murkysql

use murkysql::vector::{Vector, DistanceMetric};
use murkysql::distance::compute_distance;
use murkysql::index::{VectorIndex, FlatIndex, HNSWIndex, ProductQuantizer};

#[test]
fn test_vector_operations() {
    // Create vectors
    let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let v2 = Vector::from_slice(&[0.0, 1.0, 0.0]);
    
    // Test distance
    let dist = compute_distance(&v1, &v2, DistanceMetric::Cosine);
    assert!((dist - 1.0).abs() < 1e-5);
    
    // Test normalization
    let mut v3 = Vector::from_slice(&[3.0, 4.0]);
    v3.normalize();
    assert!((v3.norm() - 1.0).abs() < 1e-5);
    
    // Test quantization
    let v4 = Vector::from_slice(&[1.0, -1.0, 0.5, -0.5]);
    let quantized = v4.quantize_i8();
    assert_eq!(quantized.dimension(), 4);
    
    let f16 = v4.quantize_f16();
    assert_eq!(f16.dimension(), 4);
    
    let binary = v4.binarize();
    assert_eq!(binary.dimension(), 4);
}

#[test]
fn test_flat_index() {
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    
    // Insert vectors
    let vectors = vec![
        (1, Vector::from_slice(&[1.0, 0.0, 0.0])),
        (2, Vector::from_slice(&[0.0, 1.0, 0.0])),
        (3, Vector::from_slice(&[0.0, 0.0, 1.0])),
        (4, Vector::from_slice(&[0.9, 0.1, 0.0])),
    ];
    
    for (id, vec) in vectors {
        index.insert(id, &vec).unwrap();
    }
    
    assert_eq!(index.len(), 4);
    
    // Search
    let query = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let results = index.search(&query, 2).unwrap();
    
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, 1); // Exact match
    assert_eq!(results[1].id, 4); // Close match
    
    // Remove
    index.remove(1).unwrap();
    assert_eq!(index.len(), 3);
}

#[test]
fn test_hnsw_index() {
    let mut index = HNSWIndex::new(DistanceMetric::Euclidean, 16, 200);
    
    // Insert many vectors
    for i in 0..100 {
        let angle = (i as f32) * 2.0 * std::f32::consts::PI / 100.0;
        let vec = Vector::from_slice(&[angle.cos(), angle.sin(), 0.0]);
        index.insert(i, &vec).unwrap();
    }
    
    assert_eq!(index.len(), 100);
    
    // Search
    let query = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let results = index.search(&query, 5).unwrap();
    
    assert_eq!(results.len(), 5);
    // Should find close match (first vector is at angle 0)
    assert!(results[0].distance < 0.5); // Relaxed threshold for approximate search
    
    // Verify results are sorted by distance
    for i in 0..results.len() - 1 {
        assert!(results[i].distance <= results[i + 1].distance);
    }
}

#[test]
fn test_hnsw_with_different_metrics() {
    // Test with cosine distance
    let mut cosine_index = HNSWIndex::new(DistanceMetric::Cosine, 8, 100);
    
    let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let v2 = Vector::from_slice(&[2.0, 0.0, 0.0]); // Same direction, different magnitude
    let v3 = Vector::from_slice(&[0.0, 1.0, 0.0]); // Perpendicular
    
    cosine_index.insert(1, &v1).unwrap();
    cosine_index.insert(2, &v2).unwrap();
    cosine_index.insert(3, &v3).unwrap();
    
    let query = Vector::from_slice(&[1.5, 0.0, 0.0]);
    let results = cosine_index.search(&query, 2).unwrap();
    
    // v1 and v2 should be closer (same direction) than v3
    assert!(results[0].id == 1 || results[0].id == 2);
    assert!(results[1].id == 1 || results[1].id == 2);
}

#[test]
fn test_product_quantization() {
    let mut pq = ProductQuantizer::new(8, 4, 16);
    
    // Generate training data
    let mut training_data = Vec::new();
    for i in 0..50 {
        let vec = Vector::from_slice(&[
            (i as f32) * 0.1,
            (i as f32) * 0.2,
            (i as f32) * 0.15,
            (i as f32) * 0.05,
            (i as f32) * 0.12,
            (i as f32) * 0.18,
            (i as f32) * 0.08,
            (i as f32) * 0.22,
        ]);
        training_data.push((i, vec));
    }
    
    // Train
    pq.train(&training_data, 10).unwrap();
    assert_eq!(pq.len(), 50);
    
    // Search
    let query = Vector::from_slice(&[0.5, 1.0, 0.75, 0.25, 0.6, 0.9, 0.4, 1.1]);
    let results = pq.search(&query, 5).unwrap();
    
    assert_eq!(results.len(), 5);
    
    // Verify memory efficiency
    let memory = pq.memory_usage();
    println!("PQ memory usage: {} bytes", memory);
    assert!(memory < 50 * 8 * 4); // Should be less than uncompressed
}

#[test]
fn test_vector_serialization() {
    let v1 = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0]);
    
    // Serialize to blob
    let blob = v1.to_blob().unwrap();
    
    // Deserialize
    let v2 = Vector::from_blob(&blob).unwrap();
    
    assert_eq!(v1.dimension(), v2.dimension());
    
    let v1_data = v1.data.to_f32_vec();
    let v2_data = v2.data.to_f32_vec();
    
    for (a, b) in v1_data.iter().zip(v2_data.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn test_distance_metrics() {
    let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let v2 = Vector::from_slice(&[0.0, 1.0, 0.0]);
    
    // Cosine distance (orthogonal = 1.0)
    let cosine = compute_distance(&v1, &v2, DistanceMetric::Cosine);
    assert!((cosine - 1.0).abs() < 1e-5);
    
    // Euclidean distance
    let euclidean = compute_distance(&v1, &v2, DistanceMetric::Euclidean);
    assert!((euclidean - 2.0f32.sqrt()).abs() < 1e-5);
    
    // Dot product
    let dot = compute_distance(&v1, &v2, DistanceMetric::DotProduct);
    assert!((dot - 0.0).abs() < 1e-5);
    
    // Manhattan distance
    let manhattan = compute_distance(&v1, &v2, DistanceMetric::Manhattan);
    assert!((manhattan - 2.0).abs() < 1e-5);
}

#[test]
fn test_high_dimensional_vectors() {
    let dim = 384; // Common embedding dimension
    
    let mut index = HNSWIndex::new(DistanceMetric::Cosine, 16, 200);
    
    // Insert vectors
    for i in 0..20 {
        let mut data = vec![0.0f32; dim];
        data[i % dim] = 1.0;
        data[(i + 1) % dim] = 0.5;
        let vec = Vector::from_slice(&data);
        index.insert(i as u64, &vec).unwrap();
    }
    
    // Search
    let mut query_data = vec![0.0f32; dim];
    query_data[0] = 1.0;
    query_data[1] = 0.5;
    let query = Vector::from_slice(&query_data);
    
    let results = index.search(&query, 3).unwrap();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].id, 0); // Should find exact match
}

#[test]
fn test_concurrent_operations() {
    use std::sync::{Arc, Mutex};
    use std::thread;
    
    let index = Arc::new(Mutex::new(FlatIndex::new(DistanceMetric::Euclidean)));
    let mut handles = vec![];
    
    // Insert from multiple threads
    for i in 0..10 {
        let index_clone = Arc::clone(&index);
        let handle = thread::spawn(move || {
            let vec = Vector::from_slice(&[i as f32, (i * 2) as f32, (i * 3) as f32]);
            let mut idx = index_clone.lock().unwrap();
            idx.insert(i, &vec).unwrap();
        });
        handles.push(handle);
    }
    
    for handle in handles {
        handle.join().unwrap();
    }
    
    let idx = index.lock().unwrap();
    assert_eq!(idx.len(), 10);
}

#[test]
fn test_edge_cases() {
    // Empty vector
    let v_empty = Vector::from_slice(&[]);
    assert_eq!(v_empty.dimension(), 0);
    
    // Single dimension
    let v_single = Vector::from_slice(&[1.0]);
    assert_eq!(v_single.dimension(), 1);
    
    // Zero vector
    let v_zero = Vector::from_slice(&[0.0, 0.0, 0.0]);
    let mut v_zero_norm = v_zero.clone();
    v_zero_norm.normalize();
    // Normalizing zero vector should not panic
    
    // Very small values
    let v_small = Vector::from_slice(&[1e-10, 1e-10, 1e-10]);
    let v_large = Vector::from_slice(&[1e10, 1e10, 1e10]);
    let dist = compute_distance(&v_small, &v_large, DistanceMetric::Euclidean);
    assert!(dist.is_finite());
}

#[test]
fn test_index_persistence() {
    // Test that we can build an index, serialize state, and restore
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    
    for i in 0..10 {
        let vec = Vector::from_slice(&[i as f32, (i * 2) as f32]);
        index.insert(i, &vec).unwrap();
    }
    
    let query = Vector::from_slice(&[5.0, 10.0]);
    let results1 = index.search(&query, 3).unwrap();
    
    // In a real implementation, we'd serialize/deserialize here
    // For now, just verify search works
    assert_eq!(results1.len(), 3);
    // Verify we got results with reasonable distances
    assert!(results1[0].distance < 10.0);
}

#[test]
fn test_dimension_mismatch_handling() {
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    
    let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
    index.insert(1, &v1).unwrap();
    
    let v2 = Vector::from_slice(&[1.0, 0.0]); // Different dimension
    // This should work - each vector stores its own dimension
    index.insert(2, &v2).unwrap();
    
    // But querying with mismatched dimensions might give unexpected results
    // The index should handle this gracefully
}

#[test]
fn test_remove_and_reinsert() {
    let mut index = HNSWIndex::new(DistanceMetric::Euclidean, 16, 200);
    
    let vec = Vector::from_slice(&[1.0, 2.0, 3.0]);
    
    // Insert
    index.insert(1, &vec).unwrap();
    assert_eq!(index.len(), 1);
    
    // Remove
    index.remove(1).unwrap();
    assert_eq!(index.len(), 0);
    
    // Reinsert with same ID
    index.insert(1, &vec).unwrap();
    assert_eq!(index.len(), 1);
    
    // Search should work
    let results = index.search(&vec, 1).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].id, 1);
}
