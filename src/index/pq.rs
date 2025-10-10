//! Product Quantization for memory-efficient vector storage

use crate::vector::Vector;
use crate::distance::euclidean_distance;
use std::collections::HashMap;

/// Codebook for a subvector space
#[derive(Clone, Debug)]
pub struct Codebook {
    /// Centroids (cluster centers)
    pub centroids: Vec<Vec<f32>>,
    /// Dimension of each centroid
    pub dimension: usize,
}

impl Codebook {
    /// Create empty codebook
    pub fn new(num_clusters: usize, dimension: usize) -> Self {
        Self {
            centroids: vec![vec![0.0; dimension]; num_clusters],
            dimension,
        }
    }

    /// Find nearest centroid to a subvector
    pub fn nearest(&self, subvec: &[f32]) -> u8 {
        let mut min_dist = f32::MAX;
        let mut min_idx = 0u8;

        for (i, centroid) in self.centroids.iter().enumerate() {
            let dist = euclidean_distance(subvec, centroid);
            if dist < min_dist {
                min_dist = dist;
                min_idx = i as u8;
            }
        }

        min_idx
    }

    /// Train codebook using k-means
    pub fn train(&mut self, subvectors: &[Vec<f32>], max_iterations: usize) {
        if subvectors.is_empty() {
            return;
        }

        let num_clusters = self.centroids.len();
        
        // Initialize centroids with random subvectors
        for (i, centroid) in self.centroids.iter_mut().enumerate().take(num_clusters.min(subvectors.len())) {
            *centroid = subvectors[i * subvectors.len() / num_clusters].clone();
        }

        // K-means iterations
        for _ in 0..max_iterations {
            // Assignment step
            let mut assignments = vec![Vec::new(); num_clusters];
            
            for subvec in subvectors {
                let cluster = self.nearest(subvec);
                assignments[cluster as usize].push(subvec.clone());
            }

            // Update step
            let mut changed = false;
            for (i, cluster_vecs) in assignments.iter().enumerate() {
                if cluster_vecs.is_empty() {
                    continue;
                }

                let new_centroid = compute_centroid(cluster_vecs);
                if new_centroid != self.centroids[i] {
                    self.centroids[i] = new_centroid;
                    changed = true;
                }
            }

            if !changed {
                break;
            }
        }
    }
}

/// Compute centroid (mean) of vectors
fn compute_centroid(vectors: &[Vec<f32>]) -> Vec<f32> {
    if vectors.is_empty() {
        return Vec::new();
    }

    let dim = vectors[0].len();
    let mut centroid = vec![0.0; dim];

    for vec in vectors {
        for (i, &val) in vec.iter().enumerate() {
            centroid[i] += val;
        }
    }

    let count = vectors.len() as f32;
    for val in &mut centroid {
        *val /= count;
    }

    centroid
}

/// Product Quantizer
pub struct ProductQuantizer {
    /// Number of subvectors
    pub num_subvectors: usize,
    /// Codebooks for each subvector
    pub codebooks: Vec<Codebook>,
    /// Dimension of original vectors
    pub dimension: usize,
    /// Quantized vectors (encoded form)
    quantized: HashMap<u64, Vec<u8>>,
    /// Original vector IDs
    ids: Vec<u64>,
}

impl ProductQuantizer {
    /// Create new product quantizer
    pub fn new(dimension: usize, num_subvectors: usize, num_clusters: usize) -> Self {
        let subvec_dim = dimension / num_subvectors;
        let codebooks = vec![Codebook::new(num_clusters, subvec_dim); num_subvectors];

        Self {
            num_subvectors,
            codebooks,
            dimension,
            quantized: HashMap::new(),
            ids: Vec::new(),
        }
    }

    /// Train quantizer on sample vectors
    pub fn train(&mut self, vectors: &[(u64, Vector)], max_iterations: usize) -> Result<(), String> {
        if vectors.is_empty() {
            return Err("No vectors to train on".to_string());
        }

        let subvec_dim = self.dimension / self.num_subvectors;

        // Extract and train each subspace
        for i in 0..self.num_subvectors {
            let start = i * subvec_dim;
            let end = start + subvec_dim;

            // Extract subvectors
            let subvectors: Vec<Vec<f32>> = vectors
                .iter()
                .map(|(_, v)| {
                    let f32_vec = v.data.to_f32_vec();
                    f32_vec[start..end].to_vec()
                })
                .collect();

            // Train codebook for this subspace
            self.codebooks[i].train(&subvectors, max_iterations);
        }

        // Encode all training vectors
        for (id, vector) in vectors {
            let encoded = self.encode(vector)?;
            self.quantized.insert(*id, encoded);
            self.ids.push(*id);
        }

        Ok(())
    }

    /// Encode vector to quantized form
    pub fn encode(&self, vector: &Vector) -> Result<Vec<u8>, String> {
        let f32_vec = vector.data.to_f32_vec();
        
        if f32_vec.len() != self.dimension {
            return Err(format!(
                "Vector dimension {} does not match expected {}",
                f32_vec.len(),
                self.dimension
            ));
        }

        let subvec_dim = self.dimension / self.num_subvectors;
        let mut encoded = Vec::with_capacity(self.num_subvectors);

        for i in 0..self.num_subvectors {
            let start = i * subvec_dim;
            let end = start + subvec_dim;
            let subvec = &f32_vec[start..end];
            encoded.push(self.codebooks[i].nearest(subvec));
        }

        Ok(encoded)
    }

    /// Add encoded vector
    pub fn insert(&mut self, id: u64, encoded: Vec<u8>) {
        self.quantized.insert(id, encoded);
        self.ids.push(id);
    }

    /// Asymmetric distance computation (query to encoded vector)
    pub fn distance(&self, query: &Vector, encoded: &[u8]) -> Result<f32, String> {
        let query_vec = query.data.to_f32_vec();
        
        if query_vec.len() != self.dimension {
            return Err(format!(
                "Query dimension {} does not match expected {}",
                query_vec.len(),
                self.dimension
            ));
        }

        if encoded.len() != self.num_subvectors {
            return Err("Invalid encoded vector length".to_string());
        }

        let subvec_dim = self.dimension / self.num_subvectors;
        let mut total_dist = 0.0f32;

        for i in 0..self.num_subvectors {
            let start = i * subvec_dim;
            let end = start + subvec_dim;
            let query_subvec = &query_vec[start..end];
            
            let centroid_idx = encoded[i] as usize;
            if centroid_idx >= self.codebooks[i].centroids.len() {
                return Err("Invalid centroid index".to_string());
            }
            
            let centroid = &self.codebooks[i].centroids[centroid_idx];
            let dist = euclidean_distance(query_subvec, centroid);
            total_dist += dist * dist;
        }

        Ok(total_dist.sqrt())
    }

    /// Search for k nearest neighbors
    pub fn search(&self, query: &Vector, k: usize) -> Result<Vec<(u64, f32)>, String> {
        let mut results = Vec::new();

        for &id in &self.ids {
            if let Some(encoded) = self.quantized.get(&id) {
                let dist = self.distance(query, encoded)?;
                results.push((id, dist));
            }
        }

        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(results.into_iter().take(k).collect())
    }

    /// Get encoded vector
    pub fn get(&self, id: u64) -> Option<&Vec<u8>> {
        self.quantized.get(&id)
    }

    /// Remove vector
    pub fn remove(&mut self, id: u64) -> Option<Vec<u8>> {
        self.ids.retain(|&x| x != id);
        self.quantized.remove(&id)
    }

    /// Number of vectors
    pub fn len(&self) -> usize {
        self.quantized.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.quantized.is_empty()
    }

    /// Memory usage estimate in bytes
    pub fn memory_usage(&self) -> usize {
        // Codebooks
        let codebook_size = self.codebooks.iter()
            .map(|cb| cb.centroids.len() * cb.dimension * std::mem::size_of::<f32>())
            .sum::<usize>();
        
        // Quantized vectors (1 byte per subvector)
        let quantized_size = self.quantized.len() * self.num_subvectors;
        
        codebook_size + quantized_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_codebook_training() {
        let mut codebook = Codebook::new(4, 2);
        let subvectors = vec![
            vec![1.0, 0.0],
            vec![1.1, 0.1],
            vec![0.0, 1.0],
            vec![0.1, 1.1],
        ];
        
        codebook.train(&subvectors, 10);
        assert_eq!(codebook.centroids.len(), 4);
    }

    #[test]
    fn test_product_quantizer() {
        let mut pq = ProductQuantizer::new(4, 2, 4);
        
        let vectors = vec![
            (1, Vector::from_slice(&[1.0, 0.0, 0.0, 1.0])),
            (2, Vector::from_slice(&[0.0, 1.0, 1.0, 0.0])),
        ];
        
        pq.train(&vectors, 10).unwrap();
        assert_eq!(pq.len(), 2);
        
        let query = Vector::from_slice(&[1.0, 0.0, 0.0, 1.0]);
        let results = pq.search(&query, 1).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 1);
    }
}
