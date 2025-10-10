/// Image Similarity Search Example
/// 
/// Demonstrates how to use murkysql for image similarity search.
/// In production, you would use a CNN model to generate image embeddings.

use murkysql::vector::{Vector, VectorData};
use murkysql::index::{VectorIndex, HNSWIndex, HNSWConfig};
use murkysql::storage::VectorStorage;
use rand::Rng;

struct Image {
    id: i64,
    filename: String,
    category: String,
    embedding: Vector,
}

impl Image {
    fn new(id: i64, filename: &str, category: &str) -> Self {
        // In production, use a model like ResNet or CLIP to generate embeddings
        let embedding = generate_mock_image_embedding(filename);
        
        Self {
            id,
            filename: filename.to_string(),
            category: category.to_string(),
            embedding,
        }
    }
}

fn generate_mock_image_embedding(filename: &str) -> Vector {
    // Mock embedding - in production use a real vision model
    let mut rng = rand::thread_rng();
    let dim = 512; // Common dimension for image embeddings
    
    let seed = filename.bytes().fold(0u64, |acc, b| acc.wrapping_add(b as u64));
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    
    let data: Vec<f32> = (0..dim)
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    
    let mut vec = Vector::new(VectorData::F32(data));
    vec.normalize();
    vec
}

fn main() {
    println!("=== Image Similarity Search Example ===\n");
    
    // Sample image dataset
    let images = vec![
        Image::new(1, "cat_001.jpg", "animals"),
        Image::new(2, "dog_001.jpg", "animals"),
        Image::new(3, "cat_002.jpg", "animals"),
        Image::new(4, "mountain_001.jpg", "nature"),
        Image::new(5, "beach_001.jpg", "nature"),
        Image::new(6, "city_001.jpg", "urban"),
        Image::new(7, "dog_002.jpg", "animals"),
        Image::new(8, "forest_001.jpg", "nature"),
        Image::new(9, "building_001.jpg", "urban"),
        Image::new(10, "cat_003.jpg", "animals"),
    ];
    
    println!("Building index for {} images...", images.len());
    
    // Create storage and index
    let mut storage = VectorStorage::new();
    for img in &images {
        storage.insert(img.id, img.embedding.clone());
    }
    
    let config = HNSWConfig {
        m: 16,
        ef_construction: 200,
        ef_search: 50,
        ml: 1.0 / (16.0_f32).ln(),
    };
    
    let mut index = HNSWIndex::new(storage, config);
    
    // Build index
    for img in &images {
        index.insert(img.id).unwrap();
    }
    
    println!("Index built successfully!\n");
    
    // Find similar images
    let query_images = vec!["cat_001.jpg", "mountain_001.jpg", "city_001.jpg"];
    
    for query_filename in query_images {
        println!("Finding images similar to: {}", query_filename);
        
        let query_img = images.iter().find(|img| img.filename == query_filename).unwrap();
        let results = index.search(&query_img.embedding, 4); // Top 4 (including self)
        
        println!("Similar images:");
        for (rank, (id, distance)) in results.iter().enumerate() {
            if *id == query_img.id {
                continue; // Skip the query image itself
            }
            
            let img = images.iter().find(|i| i.id == *id).unwrap();
            let similarity = 1.0 - distance;
            println!(
                "  {}. [Similarity: {:.4}] {} ({})",
                rank,
                similarity,
                img.filename,
                img.category
            );
        }
        println!();
    }
    
    // Category-based analysis
    println!("=== Category Distribution ===");
    let mut category_counts = std::collections::HashMap::new();
    for img in &images {
        *category_counts.entry(&img.category).or_insert(0) += 1;
    }
    
    for (category, count) in category_counts {
        println!("{}: {} images", category, count);
    }
}
