//! murkysql - AI-native vector search extension for SQLite
//!
//! This extension adds high-performance vector search capabilities to SQLite,
//! written in Rust for memory safety and performance.

pub mod vector;
pub mod distance;
pub mod index;
pub mod storage;
pub mod ffi;
pub mod vtab;

// Re-export commonly used types
pub use index::{SearchResult, VectorIndex, LazyIndex, IndexCache};

pub use vector::{Vector, VectorData, DistanceMetric};
pub use distance::{compute_distance, cosine_distance, euclidean_distance};
pub use storage::{MmapVectorStorage, BatchProcessor};

/// Extension version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Extension name
pub const NAME: &str = "murkysql";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }
}
