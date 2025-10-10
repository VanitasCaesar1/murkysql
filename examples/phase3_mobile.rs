//! Phase 3 Demo: Mobile Optimization Features

use murkysql::vector::{Vector, DistanceMetric};
use murkysql::index::{VectorIndex, LazyIndex, IndexCache, IndexType};
use murkysql::{MmapVectorStorage, BatchProcessor};
use tempfile::NamedTempFile;

fn main() {
    println!("=== murkysql Phase 3: Mobile Optimization ===\n");
    
    // Demo 1: Memory-mapped storage
    demo_mmap_storage();
    
    // Demo 2: Lazy loading indexes
    demo_lazy_loading();
    
    // Demo 3: Batch operations
    demo_batch_operations();
    
    // Demo 4: Index cache management
    demo_index_cache();
    
    println!("\n=== Phase 3 Complete! ===");
    println!("\nMobile Optimizations:");
    println!("  ✓ Memory-mapped storage (minimal RAM usage)");
    println!("  ✓ Lazy loading indexes (load on-demand)");
    println!("  ✓ Batch operations (reduced overhead)");
    println!("  ✓ Index cache (automatic memory management)");
}

fn demo_mmap_storage() {
    println!("1. Memory-Mapped Storage");
    println!("   ----------------------");
    
    let temp_file = NamedTempFile::new().unwrap();
    let path = temp_file.path();
    
    // Create storage
    let mut storage = MmapVectorStorage::new(path, 128).unwrap();
    
    // Generate 10,000 vectors
    println!("   Creating 10,000 vectors (128 dimensions)...");
    let mut vectors = Vec::new();
    for i in 0..10_000 {
        let mut data = vec![0.0f32; 128];
        data[0] = i as f32;
        data[1] = (i * 2) as f32;
        vectors.push((i, Vector::from_slice(&data)));
    }
    
    // Write to memory-mapped file
    storage.write_vectors(&vectors).unwrap();
    
    // Calculate memory savings
    let ram_usage = storage.memory_usage();
    let full_ram = 10_000 * 128 * std::mem::size_of::<f32>();
    
    println!("   Full RAM usage:   {} KB", full_ram / 1024);
    println!("   Mmap RAM usage:   {} KB", ram_usage / 1024);
    println!("   Memory savings:   {:.1}x", full_ram as f32 / ram_usage as f32);
    
    // Access random vectors (no full load needed)
    let v = storage.get(5000).unwrap();
    let v_data = v.data.to_f32_vec();
    println!("   Random access:    vector[5000][0] = {}", v_data[0]);
    println!();
}

fn demo_lazy_loading() {
    println!("2. Lazy Loading Indexes");
    println!("   ---------------------");
    
    let temp_file = NamedTempFile::new().unwrap();
    let mut index = LazyIndex::new(
        temp_file.path(),
        IndexType::HNSW { m: 16, ef_construction: 200 },
        DistanceMetric::Cosine,
        30, // Auto-unload after 30 seconds
    );
    
    println!("   Index created (not loaded)");
    println!("   Memory usage:     {} bytes", index.memory_usage());
    println!("   Is loaded:        {}", index.is_loaded());
    
    // Insert triggers load
    println!("\n   Inserting vectors...");
    for i in 0..100 {
        let angle = (i as f32) * 2.0 * std::f32::consts::PI / 100.0;
        let vec = Vector::from_slice(&[angle.cos(), angle.sin(), 0.0]);
        index.insert(i, &vec).unwrap();
    }
    
    println!("   Index auto-loaded on first insert");
    println!("   Memory usage:     {} bytes", index.memory_usage());
    println!("   Is loaded:        {}", index.is_loaded());
    println!("   Vectors:          {}", index.len());
    
    // Manual unload
    index.unload();
    println!("\n   After manual unload:");
    println!("   Memory usage:     {} bytes", index.memory_usage());
    println!("   Is loaded:        {}", index.is_loaded());
    println!("   Vectors (cached): {}", index.len());
    println!();
}

fn demo_batch_operations() {
    println!("3. Batch Operations");
    println!("   -----------------");
    
    let mut batch = BatchProcessor::new(100);
    
    println!("   Batch size:       100 vectors");
    println!("   Processing 250 vectors...");
    
    let mut batches_processed = 0;
    for i in 0..250 {
        let vec = Vector::from_slice(&[i as f32, (i * 2) as f32]);
        
        if let Some(ready_batch) = batch.add(i, vec) {
            batches_processed += 1;
            println!("   Batch {} ready:    {} vectors", batches_processed, ready_batch.len());
        }
    }
    
    // Flush remaining
    let remaining = batch.flush();
    if !remaining.is_empty() {
        batches_processed += 1;
        println!("   Final batch:      {} vectors", remaining.len());
    }
    
    println!("   Total batches:    {}", batches_processed);
    println!("   Overhead reduced: {:.1}x", 250.0 / batches_processed as f32);
    println!();
}

fn demo_index_cache() {
    println!("4. Index Cache Management");
    println!("   ----------------------");
    
    let mut cache = IndexCache::new(50); // 50MB budget
    
    // Add multiple indexes
    for i in 0..5 {
        let temp_file = NamedTempFile::new().unwrap();
        let index = LazyIndex::new(
            temp_file.path(),
            IndexType::Flat,
            DistanceMetric::Cosine,
            60,
        );
        cache.add(format!("index_{}", i), index);
    }
    
    let stats = cache.stats();
    println!("   Memory budget:    {} MB", stats.memory_budget_bytes / 1024 / 1024);
    println!("   Total indexes:    {}", stats.total_indexes);
    println!("   Loaded indexes:   {}", stats.loaded_indexes);
    println!("   Memory usage:     {} KB", stats.memory_usage_bytes / 1024);
    
    // Load some indexes
    println!("\n   Loading indexes...");
    for i in 0..3 {
        if let Some(index) = cache.get_mut(&format!("index_{}", i)) {
            let vec = Vector::from_slice(&[1.0, 0.0, 0.0]);
            index.insert(i * 100, &vec).unwrap();
        }
    }
    
    let stats = cache.stats();
    println!("   Loaded indexes:   {}", stats.loaded_indexes);
    println!("   Memory usage:     {} KB", stats.memory_usage_bytes / 1024);
    
    // Auto-evict if over budget (simulated)
    println!("\n   Cache management:");
    println!("   - Automatic LRU eviction");
    println!("   - Timeout-based unloading");
    println!("   - Memory budget enforcement");
    println!();
}
