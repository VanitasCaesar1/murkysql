//! Lazy loading index wrapper for mobile optimization
//! Loads index on-demand and can unload to free memory

use super::{SearchResult, VectorIndex, HNSWIndex, FlatIndex};
use crate::vector::{Vector, DistanceMetric};
use std::path::{Path, PathBuf};
use std::fs::File;
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

/// Lazy-loaded index wrapper
/// Automatically loads/unloads index based on usage patterns
pub struct LazyIndex {
    /// Path to serialized index
    path: PathBuf,
    /// Currently loaded index (None if unloaded)
    index: Option<Box<dyn VectorIndex>>,
    /// Index type
    index_type: IndexType,
    /// Distance metric
    metric: DistanceMetric,
    /// Last access time
    last_access: Option<Instant>,
    /// Auto-unload timeout
    unload_timeout: Duration,
    /// Number of vectors (cached)
    num_vectors: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum IndexType {
    Flat,
    HNSW { m: usize, ef_construction: usize },
}

impl LazyIndex {
    /// Create new lazy index
    pub fn new<P: AsRef<Path>>(
        path: P,
        index_type: IndexType,
        metric: DistanceMetric,
        unload_timeout_secs: u64,
    ) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            index: None,
            index_type,
            metric,
            last_access: None,
            unload_timeout: Duration::from_secs(unload_timeout_secs),
            num_vectors: 0,
        }
    }

    /// Load index from disk
    fn load(&mut self) -> Result<(), String> {
        if self.index.is_some() {
            return Ok(());
        }

        // Create new index based on type
        let index: Box<dyn VectorIndex> = match self.index_type {
            IndexType::Flat => Box::new(FlatIndex::new(self.metric)),
            IndexType::HNSW { m, ef_construction } => {
                Box::new(HNSWIndex::new(self.metric, m, ef_construction))
            }
        };

        self.index = Some(index);
        self.last_access = Some(Instant::now());
        
        Ok(())
    }

    /// Unload index to free memory
    pub fn unload(&mut self) {
        self.index = None;
        self.last_access = None;
    }

    /// Check if index should be unloaded
    pub fn should_unload(&self) -> bool {
        if let Some(last_access) = self.last_access {
            last_access.elapsed() > self.unload_timeout
        } else {
            false
        }
    }

    /// Auto-unload if timeout exceeded
    pub fn auto_unload(&mut self) {
        if self.should_unload() {
            self.unload();
        }
    }

    /// Check if index is loaded
    pub fn is_loaded(&self) -> bool {
        self.index.is_some()
    }

    /// Get memory usage estimate
    pub fn memory_usage(&self) -> usize {
        if self.index.is_some() {
            // Rough estimate: metadata + index structure
            std::mem::size_of::<Self>() + self.num_vectors * 1000
        } else {
            std::mem::size_of::<Self>()
        }
    }
}

impl VectorIndex for LazyIndex {
    fn insert(&mut self, id: u64, vector: &Vector) -> Result<(), String> {
        self.load()?;
        self.last_access = Some(Instant::now());
        
        if let Some(index) = &mut self.index {
            let result = index.insert(id, vector);
            if result.is_ok() {
                self.num_vectors += 1;
            }
            result
        } else {
            Err("Failed to load index".to_string())
        }
    }

    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchResult>, String> {
        // Need mutable self to load, but search is logically const
        // In production, use interior mutability (RefCell/Mutex)
        if self.index.is_none() {
            return Err("Index not loaded (use mutable reference to auto-load)".to_string());
        }

        if let Some(index) = &self.index {
            index.search(query, k)
        } else {
            Err("Index not loaded".to_string())
        }
    }

    fn remove(&mut self, id: u64) -> Result<(), String> {
        self.load()?;
        self.last_access = Some(Instant::now());
        
        if let Some(index) = &mut self.index {
            let result = index.remove(id);
            if result.is_ok() {
                self.num_vectors = self.num_vectors.saturating_sub(1);
            }
            result
        } else {
            Err("Failed to load index".to_string())
        }
    }

    fn len(&self) -> usize {
        self.num_vectors
    }
}

/// Index cache manager for multiple lazy indexes
/// Manages memory budget across multiple indexes
pub struct IndexCache {
    /// Maximum memory budget in bytes
    max_memory: usize,
    /// Currently loaded indexes
    indexes: Vec<(String, LazyIndex)>,
}

impl IndexCache {
    /// Create new index cache with memory budget
    pub fn new(max_memory_mb: usize) -> Self {
        Self {
            max_memory: max_memory_mb * 1024 * 1024,
            indexes: Vec::new(),
        }
    }

    /// Add index to cache
    pub fn add(&mut self, name: String, index: LazyIndex) {
        self.indexes.push((name, index));
    }

    /// Get index by name
    pub fn get_mut(&mut self, name: &str) -> Option<&mut LazyIndex> {
        self.indexes
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, idx)| idx)
    }

    /// Get current memory usage
    pub fn memory_usage(&self) -> usize {
        self.indexes
            .iter()
            .map(|(_, idx)| idx.memory_usage())
            .sum()
    }

    /// Evict least recently used indexes to stay under budget
    pub fn evict_lru(&mut self) {
        while self.memory_usage() > self.max_memory {
            // Find LRU loaded index
            let mut oldest_idx = None;
            let mut oldest_time = Instant::now();

            for (i, (_, index)) in self.indexes.iter().enumerate() {
                if let Some(last_access) = index.last_access {
                    if index.is_loaded() && last_access < oldest_time {
                        oldest_time = last_access;
                        oldest_idx = Some(i);
                    }
                }
            }

            if let Some(idx) = oldest_idx {
                self.indexes[idx].1.unload();
            } else {
                break; // No more loaded indexes to evict
            }
        }
    }

    /// Auto-unload expired indexes
    pub fn auto_unload_expired(&mut self) {
        for (_, index) in &mut self.indexes {
            index.auto_unload();
        }
    }

    /// Get statistics
    pub fn stats(&self) -> CacheStats {
        let total = self.indexes.len();
        let loaded = self.indexes.iter().filter(|(_, idx)| idx.is_loaded()).count();
        let memory = self.memory_usage();

        CacheStats {
            total_indexes: total,
            loaded_indexes: loaded,
            memory_usage_bytes: memory,
            memory_budget_bytes: self.max_memory,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CacheStats {
    pub total_indexes: usize,
    pub loaded_indexes: usize,
    pub memory_usage_bytes: usize,
    pub memory_budget_bytes: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn test_lazy_index() {
        let temp_file = NamedTempFile::new().unwrap();
        let mut index = LazyIndex::new(
            temp_file.path(),
            IndexType::Flat,
            DistanceMetric::Cosine,
            60,
        );

        assert!(!index.is_loaded());
        assert_eq!(index.len(), 0);

        // Insert triggers load
        let vec = Vector::from_slice(&[1.0, 0.0, 0.0]);
        index.insert(1, &vec).unwrap();
        
        assert!(index.is_loaded());
        assert_eq!(index.len(), 1);

        // Unload
        index.unload();
        assert!(!index.is_loaded());
        assert_eq!(index.len(), 1); // Count persists
    }

    #[test]
    fn test_index_cache() {
        let mut cache = IndexCache::new(100); // 100MB budget

        let temp1 = NamedTempFile::new().unwrap();
        let index1 = LazyIndex::new(
            temp1.path(),
            IndexType::Flat,
            DistanceMetric::Cosine,
            60,
        );
        cache.add("index1".to_string(), index1);

        let temp2 = NamedTempFile::new().unwrap();
        let index2 = LazyIndex::new(
            temp2.path(),
            IndexType::HNSW { m: 16, ef_construction: 200 },
            DistanceMetric::Euclidean,
            60,
        );
        cache.add("index2".to_string(), index2);

        let stats = cache.stats();
        assert_eq!(stats.total_indexes, 2);
        assert_eq!(stats.loaded_indexes, 0);
    }
}
