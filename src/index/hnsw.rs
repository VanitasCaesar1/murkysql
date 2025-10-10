//! HNSW (Hierarchical Navigable Small World) index
//! Full implementation with graph-based approximate nearest neighbor search

use super::{SearchResult, VectorIndex};
use crate::vector::{DistanceMetric, Vector};
use crate::distance::compute_distance;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Ordering;

/// Node in the HNSW graph
#[derive(Clone)]
struct Node {
    id: u64,
    vector: Vector,
    /// Neighbors at each layer (layer 0 is bottom, most dense)
    connections: Vec<Vec<u64>>,
}

/// Distance and ID for priority queue
#[derive(Clone)]
struct DistNode {
    dist: f32,
    id: u64,
}

impl PartialEq for DistNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}

impl Eq for DistNode {}

impl PartialOrd for DistNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // Reverse for min-heap
        other.dist.partial_cmp(&self.dist)
    }
}

impl Ord for DistNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

/// HNSW Index configuration and state
pub struct HNSWIndex {
    /// Distance metric
    metric: DistanceMetric,
    /// Max connections per layer (M in paper)
    m: usize,
    /// Max connections for layer 0 (M0 = 2*M typically)
    m0: usize,
    /// Size of dynamic candidate list (ef_construction in paper)
    ef_construction: usize,
    /// Level generation probability multiplier
    ml: f64,
    /// All nodes in the graph
    nodes: HashMap<u64, Node>,
    /// Entry point (top-level node)
    entry_point: Option<u64>,
    /// Maximum layer in the graph
    max_layer: usize,
}

impl HNSWIndex {
    /// Create new HNSW index
    pub fn new(metric: DistanceMetric, m: usize, ef_construction: usize) -> Self {
        Self {
            metric,
            m,
            m0: m * 2,
            ef_construction,
            ml: 1.0 / (m as f64).ln(),
            nodes: HashMap::new(),
            entry_point: None,
            max_layer: 0,
        }
    }

    /// Select layer for new element using exponential decay
    fn select_layer(&self) -> usize {
        let uniform: f64 = rand::random();
        ((-uniform.ln() * self.ml).floor() as usize).min(16) // Cap at 16 layers
    }

    /// Get max connections for a layer
    fn max_connections(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m0
        } else {
            self.m
        }
    }

    /// Compute distance between two nodes
    fn distance(&self, a_id: u64, b_id: u64) -> f32 {
        let a = &self.nodes[&a_id].vector;
        let b = &self.nodes[&b_id].vector;
        compute_distance(a, b, self.metric)
    }

    /// Compute distance from query to node
    fn distance_to_query(&self, query: &Vector, node_id: u64) -> f32 {
        let node = &self.nodes[&node_id].vector;
        compute_distance(query, node, self.metric)
    }

    /// Search for ef nearest neighbors on a layer
    fn search_layer(
        &self,
        query: &Vector,
        entry_points: &[u64],
        ef: usize,
        layer: usize,
    ) -> Vec<u64> {
        let mut visited = HashSet::new();
        let mut candidates = BinaryHeap::new();
        let mut w = BinaryHeap::new(); // Result set

        // Initialize with entry points
        for &ep in entry_points {
            let dist = self.distance_to_query(query, ep);
            candidates.push(DistNode { dist: -dist, id: ep }); // Negate for max-heap
            w.push(DistNode { dist, id: ep });
            visited.insert(ep);
        }

        // Greedy search
        while let Some(DistNode { dist: c_dist, id: c_id }) = candidates.pop() {
            let c_dist = -c_dist; // Negate back
            
            // Get furthest element in result set
            let f_dist = w.peek().map(|n| n.dist).unwrap_or(f32::MAX);
            
            if c_dist > f_dist {
                break; // All candidates are further than furthest result
            }

            // Check neighbors
            if let Some(node) = self.nodes.get(&c_id) {
                if layer < node.connections.len() {
                    for &neighbor_id in &node.connections[layer] {
                        if visited.insert(neighbor_id) {
                            let dist = self.distance_to_query(query, neighbor_id);
                            let f_dist = w.peek().map(|n| n.dist).unwrap_or(f32::MAX);

                            if dist < f_dist || w.len() < ef {
                                candidates.push(DistNode { dist: -dist, id: neighbor_id });
                                w.push(DistNode { dist, id: neighbor_id });

                                // Prune result set
                                if w.len() > ef {
                                    w.pop();
                                }
                            }
                        }
                    }
                }
            }
        }

        // Return IDs sorted by distance
        let mut results: Vec<_> = w.into_iter().collect();
        results.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        results.into_iter().map(|n| n.id).collect()
    }

    /// Select M neighbors using heuristic
    fn select_neighbors(&self, candidates: &[u64], m: usize) -> Vec<u64> {
        if candidates.len() <= m {
            return candidates.to_vec();
        }

        // Simple strategy: take M closest
        // TODO: Implement heuristic from paper for better graph quality
        candidates[..m].to_vec()
    }

    /// Add bidirectional connections
    fn connect_neighbors(
        &mut self,
        node_id: u64,
        neighbors: Vec<u64>,
        layer: usize,
    ) -> Result<(), String> {
        // Set outgoing connections
        if let Some(node) = self.nodes.get_mut(&node_id) {
            while node.connections.len() <= layer {
                node.connections.push(Vec::new());
            }
            node.connections[layer] = neighbors.clone();
        }

        // Add bidirectional links
        let max_conn = self.max_connections(layer);
        
        for neighbor_id in neighbors {
            if let Some(neighbor) = self.nodes.get_mut(&neighbor_id) {
                while neighbor.connections.len() <= layer {
                    neighbor.connections.push(Vec::new());
                }

                // Add if not already present
                if !neighbor.connections[layer].contains(&node_id) {
                    neighbor.connections[layer].push(node_id);

                    // Prune if exceeds max connections
                    if neighbor.connections[layer].len() > max_conn {
                        // Prune furthest neighbor - collect data first to avoid borrow conflict
                        let neighbor_vec = neighbor.vector.clone();
                        let conn_ids: Vec<u64> = neighbor.connections[layer].clone();
                        
                        // Release mutable borrow before accessing self.nodes again
                        
                        let mut conn_with_dist: Vec<_> = conn_ids
                            .iter()
                            .map(|&id| {
                                let other_vec = self.nodes.get(&id).map(|n| &n.vector);
                                let dist = if let Some(ov) = other_vec {
                                    compute_distance(&neighbor_vec, ov, self.metric)
                                } else {
                                    f32::MAX
                                };
                                (id, dist)
                            })
                            .collect();
                        
                        conn_with_dist.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
                        
                        // Update with pruned connections
                        if let Some(neighbor) = self.nodes.get_mut(&neighbor_id) {
                            neighbor.connections[layer] = conn_with_dist
                                .into_iter()
                                .take(max_conn)
                                .map(|(id, _)| id)
                                .collect();
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

impl VectorIndex for HNSWIndex {
    fn insert(&mut self, id: u64, vector: &Vector) -> Result<(), String> {
        let layer = self.select_layer();
        
        // Create new node
        let node = Node {
            id,
            vector: vector.clone(),
            connections: Vec::new(),
        };
        self.nodes.insert(id, node);

        // If first element, set as entry point
        if self.entry_point.is_none() {
            self.entry_point = Some(id);
            self.max_layer = layer;
            return Ok(());
        }

        let entry_point = self.entry_point.unwrap();
        let mut ep = vec![entry_point];

        // Search from top layer to target layer
        for l in (layer + 1..=self.max_layer).rev() {
            let nearest = self.search_layer(vector, &ep, 1, l);
            ep = nearest;
        }

        // Insert at layers [0..layer]
        for l in (0..=layer).rev() {
            let candidates = self.search_layer(vector, &ep, self.ef_construction, l);
            let m = self.max_connections(l);
            let neighbors = self.select_neighbors(&candidates, m);
            self.connect_neighbors(id, neighbors, l)?;
            ep = candidates;
        }

        // Update entry point if new node is higher
        if layer > self.max_layer {
            self.max_layer = layer;
            self.entry_point = Some(id);
        }

        Ok(())
    }

    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchResult>, String> {
        if self.entry_point.is_none() {
            return Ok(Vec::new());
        }

        let entry_point = self.entry_point.unwrap();
        let mut ep = vec![entry_point];

        // Search from top to layer 1
        for l in (1..=self.max_layer).rev() {
            let nearest = self.search_layer(query, &ep, 1, l);
            ep = nearest;
        }

        // Search at layer 0 with larger ef
        let ef = k.max(self.ef_construction);
        let candidates = self.search_layer(query, &ep, ef, 0);

        // Convert to SearchResult
        let mut results: Vec<SearchResult> = candidates
            .into_iter()
            .take(k)
            .map(|id| SearchResult {
                id,
                distance: self.distance_to_query(query, id),
            })
            .collect();

        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
        Ok(results)
    }

    fn remove(&mut self, id: u64) -> Result<(), String> {
        // Remove node
        let _node = self.nodes.remove(&id)
            .ok_or_else(|| format!("Node {} not found", id))?;

        // Remove all connections to this node
        for (_, other_node) in self.nodes.iter_mut() {
            for layer_connections in &mut other_node.connections {
                layer_connections.retain(|&nid| nid != id);
            }
        }

        // Update entry point if needed
        if self.entry_point == Some(id) {
            self.entry_point = self.nodes.keys().next().copied();
            if let Some(new_ep) = self.entry_point {
                self.max_layer = self.nodes[&new_ep].connections.len().saturating_sub(1);
            } else {
                self.max_layer = 0;
            }
        }

        Ok(())
    }

    fn len(&self) -> usize {
        self.nodes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hnsw_insert_search() {
        let mut index = HNSWIndex::new(DistanceMetric::Cosine, 16, 200);
        
        // Insert vectors
        let v1 = Vector::from_slice(&[1.0, 0.0, 0.0]);
        let v2 = Vector::from_slice(&[0.9, 0.1, 0.0]);
        let v3 = Vector::from_slice(&[0.0, 1.0, 0.0]);
        
        index.insert(1, &v1).unwrap();
        index.insert(2, &v2).unwrap();
        index.insert(3, &v3).unwrap();
        
        assert_eq!(index.len(), 3);
        
        // Search
        let query = Vector::from_slice(&[1.0, 0.0, 0.0]);
        let results = index.search(&query, 2).unwrap();
        
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, 1); // Exact match
    }
}
