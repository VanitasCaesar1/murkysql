/// Recommendation System Example
/// 
/// Demonstrates how to build a simple recommendation system using murkysql.
/// This example shows product recommendations based on user preferences.

use murkysql::vector::{Vector, VectorData};
use murkysql::index::{VectorIndex, HNSWIndex, HNSWConfig};
use murkysql::storage::VectorStorage;
use rand::Rng;

struct Product {
    id: i64,
    name: String,
    category: String,
    tags: Vec<String>,
    embedding: Vector,
}

impl Product {
    fn new(id: i64, name: &str, category: &str, tags: Vec<&str>) -> Self {
        // Generate embedding based on product features
        let embedding = generate_product_embedding(name, category, &tags);
        
        Self {
            id,
            name: name.to_string(),
            category: category.to_string(),
            tags: tags.iter().map(|s| s.to_string()).collect(),
            embedding,
        }
    }
}

struct UserProfile {
    user_id: i64,
    name: String,
    preferences: Vector,
}

impl UserProfile {
    fn new(user_id: i64, name: &str, liked_products: &[&Product]) -> Self {
        // Build user profile from liked products
        let preferences = aggregate_embeddings(
            &liked_products.iter().map(|p| &p.embedding).collect::<Vec<_>>()
        );
        
        Self {
            user_id,
            name: name.to_string(),
            preferences,
        }
    }
}

fn generate_product_embedding(name: &str, category: &str, tags: &[&str]) -> Vector {
    let mut rng = rand::thread_rng();
    let dim = 256;
    
    // Create a deterministic embedding based on product features
    let combined = format!("{}-{}-{}", name, category, tags.join(","));
    let seed = combined.bytes().fold(0u64, |acc, b| acc.wrapping_add(b as u64));
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    
    let data: Vec<f32> = (0..dim)
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    
    let mut vec = Vector::new(VectorData::F32(data));
    vec.normalize();
    vec
}

fn aggregate_embeddings(embeddings: &[&Vector]) -> Vector {
    if embeddings.is_empty() {
        panic!("Cannot aggregate empty embeddings");
    }
    
    // Average the embeddings
    let dim = embeddings[0].dim();
    let mut sum = vec![0.0f32; dim];
    
    for emb in embeddings {
        if let VectorData::F32(data) = emb.data() {
            for (i, &val) in data.iter().enumerate() {
                sum[i] += val;
            }
        }
    }
    
    let count = embeddings.len() as f32;
    for val in &mut sum {
        *val /= count;
    }
    
    let mut vec = Vector::new(VectorData::F32(sum));
    vec.normalize();
    vec
}

fn main() {
    println!("=== Product Recommendation System ===\n");
    
    // Sample product catalog
    let products = vec![
        Product::new(1, "Wireless Headphones", "Electronics", vec!["audio", "bluetooth", "music"]),
        Product::new(2, "Running Shoes", "Sports", vec!["fitness", "outdoor", "athletic"]),
        Product::new(3, "Coffee Maker", "Kitchen", vec!["appliance", "coffee", "breakfast"]),
        Product::new(4, "Yoga Mat", "Sports", vec!["fitness", "yoga", "exercise"]),
        Product::new(5, "Bluetooth Speaker", "Electronics", vec!["audio", "bluetooth", "portable"]),
        Product::new(6, "Blender", "Kitchen", vec!["appliance", "smoothie", "cooking"]),
        Product::new(7, "Fitness Tracker", "Electronics", vec!["fitness", "health", "wearable"]),
        Product::new(8, "Cookbook", "Books", vec!["cooking", "recipes", "food"]),
        Product::new(9, "Dumbbells", "Sports", vec!["fitness", "strength", "exercise"]),
        Product::new(10, "Smart Watch", "Electronics", vec!["wearable", "health", "tech"]),
        Product::new(11, "Tennis Racket", "Sports", vec!["tennis", "outdoor", "athletic"]),
        Product::new(12, "Espresso Machine", "Kitchen", vec!["coffee", "appliance", "espresso"]),
    ];
    
    println!("Building product index with {} items...", products.len());
    
    // Create index
    let mut storage = VectorStorage::new();
    for product in &products {
        storage.insert(product.id, product.embedding.clone());
    }
    
    let config = HNSWConfig {
        m: 16,
        ef_construction: 200,
        ef_search: 50,
        ml: 1.0 / (16.0_f32).ln(),
    };
    
    let mut index = HNSWIndex::new(storage, config);
    
    for product in &products {
        index.insert(product.id).unwrap();
    }
    
    println!("Index built successfully!\n");
    
    // Create user profiles based on their liked products
    let user1_likes = vec![&products[0], &products[4], &products[9]]; // Electronics enthusiast
    let user2_likes = vec![&products[1], &products[3], &products[8]]; // Fitness enthusiast
    let user3_likes = vec![&products[2], &products[5], &products[11]]; // Kitchen enthusiast
    
    let users = vec![
        UserProfile::new(1, "Alice", &user1_likes),
        UserProfile::new(2, "Bob", &user2_likes),
        UserProfile::new(3, "Carol", &user3_likes),
    ];
    
    // Generate recommendations for each user
    for user in &users {
        println!("Recommendations for {}:", user.name);
        println!("Based on liked products:");
        
        let liked_ids: Vec<i64> = match user.user_id {
            1 => user1_likes.iter().map(|p| p.id).collect(),
            2 => user2_likes.iter().map(|p| p.id).collect(),
            3 => user3_likes.iter().map(|p| p.id).collect(),
            _ => vec![],
        };
        
        for id in &liked_ids {
            let product = products.iter().find(|p| p.id == *id).unwrap();
            println!("  - {} ({})", product.name, product.category);
        }
        
        println!("\nRecommended products:");
        let results = index.search(&user.preferences, 8);
        
        let mut rec_count = 0;
        for (id, distance) in results {
            // Skip products the user already liked
            if liked_ids.contains(&id) {
                continue;
            }
            
            let product = products.iter().find(|p| p.id == id).unwrap();
            let similarity = 1.0 - distance;
            
            println!(
                "  {}. [Match: {:.2}%] {} - {} ({})",
                rec_count + 1,
                similarity * 100.0,
                product.name,
                product.category,
                product.tags.join(", ")
            );
            
            rec_count += 1;
            if rec_count >= 5 {
                break;
            }
        }
        println!();
    }
    
    // Category-based statistics
    println!("=== Catalog Statistics ===");
    let mut category_counts = std::collections::HashMap::new();
    for product in &products {
        *category_counts.entry(&product.category).or_insert(0) += 1;
    }
    
    for (category, count) in category_counts {
        println!("{}: {} products", category, count);
    }
}
