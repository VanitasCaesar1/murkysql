//! Phase 2 Demo: Complete SQL functions and HNSW index

use murkysql::vector::{Vector, DistanceMetric};
use murkysql::index::{VectorIndex, HNSWIndex, ProductQuantizer};

fn main() {
    println!("=== murkysql Phase 2 Demo ===\n");
    
    // Demo 1: Vector operations with new functions
    demo_vector_operations();
    
    // Demo 2: HNSW index for fast search
    demo_hnsw_index();
    
    // Demo 3: Product Quantization for memory efficiency
    demo_product_quantization();
    
    // Demo 4: SQL-ready vector blobs
    demo_sql_blobs();
}

fn demo_vector_operations() {
    println!("1. Vector Operations");
    println!("   -------------------");
    
    let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let v2 = Vector::from_slice(&[0.9, 0.1, 0.0]);
    
    // Distance
    let dist = murkysql::distance::compute_distance(&v1, &v2, DistanceMetric::Cosine);
    println!("   Cosine distance: {:.6}", dist);
    
    // Normalization
    let mut v3 = Vector::from_slice(&[3.0, 4.0]);
    println!("   Before normalize: norm = {:.6}", v3.norm());
    v3.normalize();
    println!("   After normalize:  norm = {:.6}", v3.norm());
    
    // Quantization
    let v4 = Vector::from_slice(&[1.5, -2.3, 0.7, -1.1]);
    let _q_i8 = v4.quantize_i8();
    let _q_f16 = v4.quantize_f16();
    let _q_bin = v4.binarize();
    
    println!("   Original: {} bytes", std::mem::size_of::<f32>() * 4);
    println!("   Int8:     {} bytes (4x savings)", std::mem::size_of::<i8>() * 4);
    println!("   Float16:  {} bytes (2x savings)", std::mem::size_of::<u16>() * 4);
    println!("   Binary:   {} bytes (32x savings)", 1);
    println!();
}

fn demo_hnsw_index() {
    println!("2. HNSW Index (Fast Approximate Search)");
    println!("   --------------------------------------");
    
    let mut index = HNSWIndex::new(DistanceMetric::Euclidean, 16, 200);
    
    // Insert 1000 vectors
    println!("   Inserting 1000 vectors...");
    for i in 0..1000 {
        let angle = (i as f32) * 2.0 * std::f32::consts::PI / 1000.0;
        let vec = Vector::from_slice(&[
            angle.cos(),
            angle.sin(),
            (i as f32) / 1000.0,
        ]);
        index.insert(i, &vec).unwrap();
    }
    
    println!("   Index size: {} vectors", index.len());
    
    // Search
    let query = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let results = index.search(&query, 5).unwrap();
    
    println!("   Top 5 results:");
    for (rank, result) in results.iter().enumerate() {
        println!("     {}. ID: {}, Distance: {:.6}", rank + 1, result.id, result.distance);
    }
    println!();
}

fn demo_product_quantization() {
    println!("3. Product Quantization (Memory Efficiency)");
    println!("   ------------------------------------------");
    
    let dimension = 128;
    let num_subvectors = 8;
    let num_clusters = 256;
    
    let mut pq = ProductQuantizer::new(dimension, num_subvectors, num_clusters);
    
    // Generate training data
    println!("   Generating {} training vectors...", 500);
    let mut training_data = Vec::new();
    for i in 0..500 {
        let mut data = vec![0.0f32; dimension];
        for j in 0..dimension {
            data[j] = ((i * j) as f32).sin() * 0.5;
        }
        training_data.push((i as u64, Vector::from_slice(&data)));
    }
    
    // Train
    println!("   Training quantizer...");
    pq.train(&training_data, 20).unwrap();
    
    // Calculate memory savings
    let original_size = 500 * dimension * std::mem::size_of::<f32>();
    let compressed_size = pq.memory_usage();
    let ratio = original_size as f32 / compressed_size as f32;
    
    println!("   Original size:    {} bytes", original_size);
    println!("   Compressed size:  {} bytes", compressed_size);
    println!("   Compression ratio: {:.2}x", ratio);
    
    // Search
    let mut query_data = vec![0.0f32; dimension];
    for j in 0..dimension {
        query_data[j] = ((5 * j) as f32).sin() * 0.5;
    }
    let query = Vector::from_slice(&query_data);
    
    let results = pq.search(&query, 3).unwrap();
    println!("   Top 3 results:");
    for (rank, (id, dist)) in results.iter().enumerate() {
        println!("     {}. ID: {}, Distance: {:.6}", rank + 1, id, dist);
    }
    println!();
}

fn demo_sql_blobs() {
    println!("4. SQL-Ready Vector Blobs");
    println!("   -----------------------");
    
    let vec = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    
    // Serialize to blob (ready for SQLite BLOB column)
    let blob = vec.to_blob().unwrap();
    println!("   Vector: dim={}, blob_size={} bytes", vec.dimension(), blob.len());
    
    // Deserialize from blob
    let restored = Vector::from_blob(&blob).unwrap();
    println!("   Restored: dim={}", restored.dimension());
    
    // Verify
    let original_data = vec.data.to_f32_vec();
    let restored_data = restored.data.to_f32_vec();
    
    let mut match_count = 0;
    for (a, b) in original_data.iter().zip(restored_data.iter()) {
        if (a - b).abs() < 1e-6 {
            match_count += 1;
        }
    }
    
    println!("   Verified: {}/{} values match", match_count, vec.dimension());
    println!();
    
    println!("=== Phase 2 Complete! ===");
    println!("\nNew SQL functions available:");
    println!("  - murkysql_distance(vec1, vec2, metric)");
    println!("  - murkysql_similarity(vec1, vec2, metric)");
    println!("  - murkysql_normalize(vec)");
    println!("  - murkysql_quantize(vec, type)");
    println!("\nNew indexes available:");
    println!("  - HNSW (fast approximate nearest neighbor)");
    println!("  - Product Quantization (memory efficient)");
}
