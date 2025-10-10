//! Simple example demonstrating murkysql usage

use murkysql::{Vector, DistanceMetric, compute_distance};
use murkysql::index::{VectorIndex, FlatIndex};

fn main() {
    println!("murkysql v{}", murkysql::VERSION);
    
    // Create some vectors
    let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
    let v2 = Vector::from_slice(&[0.0, 1.0, 0.0]);
    let v3 = Vector::from_slice(&[0.7071, 0.7071, 0.0]);
    
    // Compute distances
    println!("\nDistance computations:");
    println!("Cosine distance v1-v2: {}", 
        compute_distance(&v1, &v2, DistanceMetric::Cosine));
    println!("Cosine distance v1-v3: {}", 
        compute_distance(&v1, &v3, DistanceMetric::Cosine));
    
    // Create index
    let mut index = FlatIndex::new(DistanceMetric::Cosine);
    
    // Insert vectors
    index.insert(1, &v1).unwrap();
    index.insert(2, &v2).unwrap();
    index.insert(3, &v3).unwrap();
    
    println!("\nIndex contains {} vectors", index.len());
    
    // Search
    let query = Vector::from_slice(&[1.0, 0.1, 0.0]);
    let results = index.search(&query, 2).unwrap();
    
    println!("\nTop 2 nearest neighbors:");
    for result in results {
        println!("  ID: {}, Distance: {:.4}", result.id, result.distance);
    }
}
