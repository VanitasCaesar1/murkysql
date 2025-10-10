//! Flat (brute-force) index for baseline comparison

use super::{SearchResult, VectorIndex};
use crate::distance::compute_distance;
use crate::vector::{DistanceMetric, Vector};
use std::collections::HashMap;

/// Flat index using brute-force search
pub struct FlatIndex {
    vectors: HashMap<u64, Vector>,
    metric: DistanceMetric,
}

impl FlatIndex {
    pub fn new(metric: DistanceMetric) -> Self {
        Self {
            vectors: HashMap::new(),
            metric,
        }
    }
}

impl VectorIndex for FlatIndex {
    fn insert(&mut self, id: u64, vector: &Vector) -> Result<(), String> {
        self.vectors.insert(id, vector.clone());
        Ok(())
    }

    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchResult>, String> {
        let mut results: Vec<SearchResult> = self
            .vectors
            .iter()
            .map(|(&id, vector)| SearchResult {
                id,
                distance: compute_distance(query, vector, self.metric),
            })
            .collect();

        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results.truncate(k);

        Ok(results)
    }

    fn remove(&mut self, id: u64) -> Result<(), String> {
        self.vectors.remove(&id);
        Ok(())
    }

    fn len(&self) -> usize {
        self.vectors.len()
    }
}
