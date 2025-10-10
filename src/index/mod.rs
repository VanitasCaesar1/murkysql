//! Vector index implementations

pub mod flat;
pub mod hnsw;
pub mod pq;
pub mod lazy;

pub use flat::FlatIndex;
pub use hnsw::HNSWIndex;
pub use pq::ProductQuantizer;
pub use lazy::{LazyIndex, IndexCache, IndexType};

use crate::vector::Vector;

/// Search result with distance
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: u64,
    pub distance: f32,
}

/// Index trait
pub trait VectorIndex {
    fn insert(&mut self, id: u64, vector: &Vector) -> Result<(), String>;
    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchResult>, String>;
    fn remove(&mut self, id: u64) -> Result<(), String>;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
