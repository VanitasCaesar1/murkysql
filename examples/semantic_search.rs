/// Semantic Search Example
/// 
/// Demonstrates how to use murkysql for semantic search over text embeddings.
/// This example simulates a document search system using vector embeddings.

use murkysql::vector::{Vector, VectorData};
use murkysql::index::{VectorIndex, HNSWIndex, HNSWConfig};
use murkysql::storage::VectorStorage;
use rand::Rng;

struct Document {
    id: i64,
    title: String,
    content: String,
    embedding: Vector,
}

impl Document {
    fn new(id: i64, title: &str, content: &str) -> Self {
        // In a real application, you would use a model like sentence-transformers
        // to generate embeddings. Here we simulate with random vectors.
        let embedding = generate_mock_embedding(content);
        
        Self {
            id,
            title: title.to_string(),
            content: content.to_string(),
            embedding,
        }
    }
}

fn generate_mock_embedding(text: &str) -> Vector {
    // Mock embedding generation - in production use a real embedding model
    let mut rng = rand::thread_rng();
    let dim = 384; // Common dimension for sentence embeddings
    
    // Use text hash as seed for reproducibility
    let seed = text.bytes().fold(0u64, |acc, b| acc.wrapping_add(b as u64));
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    
    let data: Vec<f32> = (0..dim)
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    
    let mut vec = Vector::new(VectorData::F32(data));
    vec.normalize();
    vec
}

fn main() {
    println!("=== Semantic Search Example ===\n");
    
    // Sample documents
    let documents = vec![
        Document::new(
            1,
            "Introduction to Rust",
            "Rust is a systems programming language focused on safety, speed, and concurrency."
        ),
        Document::new(
            2,
            "Vector Databases",
            "Vector databases enable efficient similarity search over high-dimensional embeddings."
        ),
        Document::new(
            3,
            "Machine Learning Basics",
            "Machine learning is a subset of AI that learns patterns from data."
        ),
        Document::new(
            4,
            "SQLite Extensions",
            "SQLite can be extended with custom functions and virtual tables."
        ),
        Document::new(
            5,
            "HNSW Algorithm",
            "Hierarchical Navigable Small World graphs enable fast approximate nearest neighbor search."
        ),
        Document::new(
            6,
            "Embeddings in NLP",
            "Text embeddings represent semantic meaning as dense vectors in high-dimensional space."
        ),
        Document::new(
            7,
            "Database Indexing",
            "Indexes improve query performance by organizing data for fast retrieval."
        ),
        Document::new(
            8,
            "Neural Networks",
            "Neural networks are computational models inspired by biological neurons."
        ),
    ];
    
    println!("Indexing {} documents...", documents.len());
    
    // Create storage and index
    let mut storage = VectorStorage::new();
    for doc in &documents {
        storage.insert(doc.id, doc.embedding.clone());
    }
    
    let config = HNSWConfig {
        m: 16,
        ef_construction: 200,
        ef_search: 50,
        ml: 1.0 / (16.0_f32).ln(),
    };
    
    let mut index = HNSWIndex::new(storage, config);
    
    // Build index
    for doc in &documents {
        index.insert(doc.id).unwrap();
    }
    
    println!("Index built successfully!\n");
    
    // Perform searches
    let queries = vec![
        "How do vector databases work?",
        "Programming language features",
        "Deep learning and AI",
    ];
    
    for query in queries {
        println!("Query: \"{}\"", query);
        let query_embedding = generate_mock_embedding(query);
        
        let results = index.search(&query_embedding, 3);
        
        println!("Top 3 results:");
        for (rank, (id, distance)) in results.iter().enumerate() {
            let doc = documents.iter().find(|d| d.id == *id).unwrap();
            let similarity = 1.0 - distance; // Convert distance to similarity
            println!(
                "  {}. [Score: {:.4}] {} - {}",
                rank + 1,
                similarity,
                doc.title,
                doc.content
            );
        }
        println!();
    }
    
    // Performance stats
    println!("=== Performance Stats ===");
    println!("Total documents: {}", documents.len());
    println!("Vector dimension: 384");
    println!("Index type: HNSW");
    println!("Search complexity: O(log n)");
}
