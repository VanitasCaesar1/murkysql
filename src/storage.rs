//! Vector storage and memory management

use crate::vector::Vector;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write, Seek, SeekFrom};
use memmap2::{Mmap, MmapMut};

/// In-memory vector storage
pub struct VectorStorage {
    vectors: HashMap<u64, Vector>,
    next_id: u64,
}

impl VectorStorage {
    pub fn new() -> Self {
        Self {
            vectors: HashMap::new(),
            next_id: 0,
        }
    }

    pub fn insert(&mut self, vector: Vector) -> u64 {
        let id = self.next_id;
        self.vectors.insert(id, vector);
        self.next_id += 1;
        id
    }

    pub fn get(&self, id: u64) -> Option<&Vector> {
        self.vectors.get(&id)
    }

    pub fn remove(&mut self, id: u64) -> Option<Vector> {
        self.vectors.remove(&id)
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&u64, &Vector)> {
        self.vectors.iter()
    }
}

impl Default for VectorStorage {
    fn default() -> Self {
        Self::new()
    }
}

/// Memory-mapped vector storage for large datasets
/// Optimized for mobile devices with limited RAM
pub struct MmapVectorStorage {
    /// Path to the memory-mapped file
    file_path: PathBuf,
    /// Memory-mapped file
    mmap: Option<Mmap>,
    /// Number of vectors
    num_vectors: usize,
    /// Dimension of vectors
    dimension: usize,
    /// Vector metadata (id -> offset)
    metadata: HashMap<u64, usize>,
}

impl MmapVectorStorage {
    /// Create new memory-mapped storage
    pub fn new<P: AsRef<Path>>(path: P, dimension: usize) -> io::Result<Self> {
        Ok(Self {
            file_path: path.as_ref().to_path_buf(),
            mmap: None,
            num_vectors: 0,
            dimension,
            metadata: HashMap::new(),
        })
    }

    /// Open existing memory-mapped file
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(&path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        
        // Read header (first 16 bytes: num_vectors, dimension)
        let num_vectors = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let dimension = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        
        // Build metadata index
        let mut metadata = HashMap::new();
        let mut offset = 16;
        
        for i in 0..num_vectors {
            metadata.insert(i as u64, offset);
            offset += 8 + dimension * 4; // id (8 bytes) + vector data
        }
        
        Ok(Self {
            file_path: path.as_ref().to_path_buf(),
            mmap: Some(mmap),
            num_vectors,
            dimension,
            metadata,
        })
    }

    /// Get vector by ID without loading entire file into RAM
    pub fn get(&self, id: u64) -> Option<Vector> {
        let mmap = self.mmap.as_ref()?;
        let offset = *self.metadata.get(&id)?;
        
        // Read vector data
        let vec_start = offset + 8; // Skip ID
        let vec_end = vec_start + self.dimension * 4;
        
        if vec_end > mmap.len() {
            return None;
        }
        
        let data_slice = &mmap[vec_start..vec_end];
        let mut vec_data = vec![0.0f32; self.dimension];
        
        for (i, chunk) in data_slice.chunks_exact(4).enumerate() {
            vec_data[i] = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        
        Some(Vector::from_vec(vec_data))
    }

    /// Write vectors to file
    pub fn write_vectors(&mut self, vectors: &[(u64, Vector)]) -> io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&self.file_path)?;
        
        // Write header
        file.write_all(&(vectors.len() as u64).to_le_bytes())?;
        file.write_all(&(self.dimension as u64).to_le_bytes())?;
        
        // Write vectors
        let mut offset = 16;
        for (id, vector) in vectors {
            file.write_all(&id.to_le_bytes())?;
            
            let vec_data = vector.data.to_f32_vec();
            for &val in &vec_data {
                file.write_all(&val.to_le_bytes())?;
            }
            
            self.metadata.insert(*id, offset);
            offset += 8 + self.dimension * 4;
        }
        
        file.flush()?;
        
        // Memory map the file
        let file = File::open(&self.file_path)?;
        self.mmap = Some(unsafe { Mmap::map(&file)? });
        self.num_vectors = vectors.len();
        
        Ok(())
    }

    /// Get number of vectors
    pub fn len(&self) -> usize {
        self.num_vectors
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.num_vectors == 0
    }

    /// Get dimension
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Iterate over all vector IDs
    pub fn ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.metadata.keys().copied()
    }

    /// Estimate memory usage (much smaller than loading all vectors)
    pub fn memory_usage(&self) -> usize {
        // Only metadata is in RAM, vectors are memory-mapped
        std::mem::size_of::<Self>() + self.metadata.len() * (8 + 8)
    }
}

/// Batch processor for efficient bulk operations
/// Reduces overhead by processing multiple vectors at once
pub struct BatchProcessor {
    pending: Vec<(u64, Vector)>,
    batch_size: usize,
}

impl BatchProcessor {
    /// Create new batch processor
    pub fn new(batch_size: usize) -> Self {
        Self {
            pending: Vec::with_capacity(batch_size),
            batch_size,
        }
    }

    /// Add vector to batch
    pub fn add(&mut self, id: u64, vector: Vector) -> Option<Vec<(u64, Vector)>> {
        self.pending.push((id, vector));
        
        if self.pending.len() >= self.batch_size {
            Some(self.flush())
        } else {
            None
        }
    }

    /// Flush pending vectors
    pub fn flush(&mut self) -> Vec<(u64, Vector)> {
        std::mem::take(&mut self.pending)
    }

    /// Get number of pending vectors
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Check if batch is ready
    pub fn is_ready(&self) -> bool {
        self.pending.len() >= self.batch_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn test_mmap_storage() {
        let temp_file = NamedTempFile::new().unwrap();
        let path = temp_file.path();
        
        let mut storage = MmapVectorStorage::new(path, 3).unwrap();
        
        let vectors = vec![
            (1, Vector::from_slice(&[1.0, 2.0, 3.0])),
            (2, Vector::from_slice(&[4.0, 5.0, 6.0])),
            (3, Vector::from_slice(&[7.0, 8.0, 9.0])),
        ];
        
        storage.write_vectors(&vectors).unwrap();
        assert_eq!(storage.len(), 3);
        
        // Read back
        let v1 = storage.get(1).unwrap();
        let v1_data = v1.data.to_f32_vec();
        assert_eq!(v1_data, vec![1.0, 2.0, 3.0]);
        
        // Memory usage should be small
        let mem_usage = storage.memory_usage();
        assert!(mem_usage < 1000); // Much less than storing vectors in RAM
    }

    #[test]
    fn test_batch_processor() {
        let mut batch = BatchProcessor::new(3);
        
        assert_eq!(batch.pending_count(), 0);
        assert!(!batch.is_ready());
        
        batch.add(1, Vector::from_slice(&[1.0, 2.0]));
        assert_eq!(batch.pending_count(), 1);
        
        batch.add(2, Vector::from_slice(&[3.0, 4.0]));
        assert_eq!(batch.pending_count(), 2);
        
        let result = batch.add(3, Vector::from_slice(&[5.0, 6.0]));
        assert!(result.is_some());
        assert_eq!(result.unwrap().len(), 3);
        assert_eq!(batch.pending_count(), 0);
    }
}
