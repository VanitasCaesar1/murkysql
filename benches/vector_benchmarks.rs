use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId, Throughput};
use murkysql::distance::{cosine_distance, euclidean_distance, dot_product, manhattan_distance};
use murkysql::vector::{Vector, VectorData};
use murkysql::index::{VectorIndex, FlatIndex, HNSWIndex, HNSWConfig};
use murkysql::storage::VectorStorage;
use rand::Rng;

fn generate_random_vector(dim: usize) -> Vector {
    let mut rng = rand::thread_rng();
    let data: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
    Vector::new(VectorData::F32(data))
}

fn generate_random_vectors(count: usize, dim: usize) -> Vec<Vector> {
    (0..count).map(|_| generate_random_vector(dim)).collect()
}

// Distance function benchmarks
fn bench_distance_functions(c: &mut Criterion) {
    let mut group = c.benchmark_group("distance_functions");
    
    for dim in [128, 384, 768, 1536].iter() {
        let v1 = generate_random_vector(*dim);
        let v2 = generate_random_vector(*dim);
        
        group.throughput(Throughput::Elements(1));
        
        group.bench_with_input(BenchmarkId::new("cosine", dim), dim, |b, _| {
            b.iter(|| cosine_distance(black_box(&v1), black_box(&v2)))
        });
        
        group.bench_with_input(BenchmarkId::new("euclidean", dim), dim, |b, _| {
            b.iter(|| euclidean_distance(black_box(&v1), black_box(&v2)))
        });
        
        group.bench_with_input(BenchmarkId::new("dot_product", dim), dim, |b, _| {
            b.iter(|| dot_product(black_box(&v1), black_box(&v2)))
        });
        
        group.bench_with_input(BenchmarkId::new("manhattan", dim), dim, |b, _| {
            b.iter(|| manhattan_distance(black_box(&v1), black_box(&v2)))
        });
    }
    
    group.finish();
}

// Flat index benchmarks
fn bench_flat_index_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("flat_index_search");
    
    for size in [1000, 10000, 50000].iter() {
        let dim = 384;
        let vectors = generate_random_vectors(*size, dim);
        let query = generate_random_vector(dim);
        
        let mut storage = VectorStorage::new();
        for (i, vec) in vectors.iter().enumerate() {
            storage.insert(i as i64, vec.clone());
        }
        
        let index = FlatIndex::new(storage);
        
        group.throughput(Throughput::Elements(*size as u64));
        
        group.bench_with_input(BenchmarkId::new("k=10", size), size, |b, _| {
            b.iter(|| index.search(black_box(&query), black_box(10)))
        });
        
        group.bench_with_input(BenchmarkId::new("k=100", size), size, |b, _| {
            b.iter(|| index.search(black_box(&query), black_box(100)))
        });
    }
    
    group.finish();
}

// HNSW index benchmarks
fn bench_hnsw_index_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("hnsw_index_search");
    group.sample_size(20); // Reduce sample size for slower benchmarks
    
    for size in [1000, 10000, 50000].iter() {
        let dim = 384;
        let vectors = generate_random_vectors(*size, dim);
        let query = generate_random_vector(dim);
        
        let mut storage = VectorStorage::new();
        for (i, vec) in vectors.iter().enumerate() {
            storage.insert(i as i64, vec.clone());
        }
        
        let config = HNSWConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 50,
            ml: 1.0 / (16.0_f32).ln(),
        };
        
        let mut index = HNSWIndex::new(storage, config);
        
        // Build index
        for id in 0..*size as i64 {
            index.insert(id).unwrap();
        }
        
        group.throughput(Throughput::Elements(1));
        
        group.bench_with_input(BenchmarkId::new("k=10", size), size, |b, _| {
            b.iter(|| index.search(black_box(&query), black_box(10)))
        });
        
        group.bench_with_input(BenchmarkId::new("k=100", size), size, |b, _| {
            b.iter(|| index.search(black_box(&query), black_box(100)))
        });
    }
    
    group.finish();
}

// HNSW index build benchmarks
fn bench_hnsw_index_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("hnsw_index_build");
    group.sample_size(10); // Very slow operation
    
    for size in [1000, 5000, 10000].iter() {
        let dim = 384;
        let vectors = generate_random_vectors(*size, dim);
        
        group.throughput(Throughput::Elements(*size as u64));
        
        group.bench_with_input(BenchmarkId::new("build", size), size, |b, _| {
            b.iter(|| {
                let mut storage = VectorStorage::new();
                for (i, vec) in vectors.iter().enumerate() {
                    storage.insert(i as i64, vec.clone());
                }
                
                let config = HNSWConfig {
                    m: 16,
                    ef_construction: 200,
                    ef_search: 50,
                    ml: 1.0 / (16.0_f32).ln(),
                };
                
                let mut index = HNSWIndex::new(storage, config);
                
                for id in 0..*size as i64 {
                    index.insert(id).unwrap();
                }
                
                black_box(index)
            })
        });
    }
    
    group.finish();
}

// Vector operations benchmarks
fn bench_vector_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("vector_operations");
    
    for dim in [128, 384, 768, 1536].iter() {
        let vector = generate_random_vector(*dim);
        
        group.bench_with_input(BenchmarkId::new("normalize", dim), dim, |b, _| {
            b.iter(|| {
                let mut v = vector.clone();
                v.normalize();
                black_box(v)
            })
        });
        
        group.bench_with_input(BenchmarkId::new("serialize", dim), dim, |b, _| {
            b.iter(|| {
                let bytes = vector.to_bytes();
                black_box(bytes)
            })
        });
        
        let bytes = vector.to_bytes();
        group.bench_with_input(BenchmarkId::new("deserialize", dim), dim, |b, _| {
            b.iter(|| {
                let v = Vector::from_bytes(black_box(&bytes)).unwrap();
                black_box(v)
            })
        });
    }
    
    group.finish();
}

// Batch operations benchmarks
fn bench_batch_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_operations");
    
    let dim = 384;
    
    for batch_size in [10, 100, 1000].iter() {
        let vectors = generate_random_vectors(*batch_size, dim);
        
        group.throughput(Throughput::Elements(*batch_size as u64));
        
        group.bench_with_input(BenchmarkId::new("insert", batch_size), batch_size, |b, _| {
            b.iter(|| {
                let mut storage = VectorStorage::new();
                for (i, vec) in vectors.iter().enumerate() {
                    storage.insert(i as i64, vec.clone());
                }
                black_box(storage)
            })
        });
        
        // Batch search
        let mut storage = VectorStorage::new();
        for (i, vec) in vectors.iter().enumerate() {
            storage.insert(i as i64, vec.clone());
        }
        let index = FlatIndex::new(storage);
        let queries = generate_random_vectors(10, dim);
        
        group.bench_with_input(BenchmarkId::new("search", batch_size), batch_size, |b, _| {
            b.iter(|| {
                for query in &queries {
                    let _ = index.search(black_box(query), black_box(10));
                }
            })
        });
    }
    
    group.finish();
}

// Memory usage benchmarks
fn bench_memory_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_efficiency");
    
    let dim = 384;
    let size = 10000;
    let vectors = generate_random_vectors(size, dim);
    
    group.bench_function("storage_overhead", |b| {
        b.iter(|| {
            let mut storage = VectorStorage::new();
            for (i, vec) in vectors.iter().enumerate() {
                storage.insert(i as i64, vec.clone());
            }
            black_box(storage)
        })
    });
    
    group.finish();
}

criterion_group!(
    benches,
    bench_distance_functions,
    bench_flat_index_search,
    bench_hnsw_index_search,
    bench_hnsw_index_build,
    bench_vector_operations,
    bench_batch_operations,
    bench_memory_efficiency
);

criterion_main!(benches);
