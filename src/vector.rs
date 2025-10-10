//! Core vector data structures

use half::f16;
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum VectorError {
    #[error("Dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    
    #[error("Invalid vector data: {0}")]
    InvalidData(String),
    
    #[error("Serialization error: {0}")]
    SerializationError(String),
}

pub type Result<T> = std::result::Result<T, VectorError>;

/// Vector storage with multiple precision options
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum VectorData {
    Float32(Vec<f32>),      // Standard precision
    Float16(Vec<f16>),      // 2x memory savings
    Int8(Vec<i8>),          // 4x memory savings (quantized)
    Binary(Vec<u8>),        // 32x memory savings (binary embeddings)
}

impl VectorData {
    pub fn len(&self) -> usize {
        match self {
            VectorData::Float32(v) => v.len(),
            VectorData::Float16(v) => v.len(),
            VectorData::Int8(v) => v.len(),
            VectorData::Binary(v) => v.len() * 8, // 8 bits per byte
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get value at index as f32
    pub fn get_f32(&self, index: usize) -> Option<f32> {
        match self {
            VectorData::Float32(v) => v.get(index).copied(),
            VectorData::Float16(v) => v.get(index).map(|&x| x.to_f32()),
            VectorData::Int8(v) => v.get(index).map(|&x| x as f32),
            VectorData::Binary(v) => {
                let byte_idx = index / 8;
                let bit_idx = index % 8;
                v.get(byte_idx).map(|&byte| {
                    if (byte >> bit_idx) & 1 == 1 {
                        1.0
                    } else {
                        0.0
                    }
                })
            }
        }
    }

    /// Convert to f32 vector
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            VectorData::Float32(v) => v.clone(),
            VectorData::Float16(v) => v.iter().map(|&x| x.to_f32()).collect(),
            VectorData::Int8(v) => v.iter().map(|&x| x as f32).collect(),
            VectorData::Binary(v) => {
                let mut result = Vec::with_capacity(v.len() * 8);
                for &byte in v {
                    for i in 0..8 {
                        result.push(if (byte >> i) & 1 == 1 { 1.0 } else { 0.0 });
                    }
                }
                result
            }
        }
    }
}

/// Vector with metadata
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vector {
    pub data: VectorData,
    pub dimension: usize,
    pub norm: Option<f32>,  // Cached L2 norm
}

impl Vector {
    /// Create vector from f32 slice
    pub fn from_slice(data: &[f32]) -> Self {
        Self {
            dimension: data.len(),
            data: VectorData::Float32(data.to_vec()),
            norm: None,
        }
    }

    /// Create vector from f32 vec
    pub fn from_vec(data: Vec<f32>) -> Self {
        Self {
            dimension: data.len(),
            data: VectorData::Float32(data),
            norm: None,
        }
    }

    /// Create vector from binary data
    pub fn from_blob(blob: &[u8]) -> Result<Self> {
        bincode::deserialize(blob)
            .map_err(|e| VectorError::SerializationError(e.to_string()))
    }

    /// Serialize to binary
    pub fn to_blob(&self) -> Result<Vec<u8>> {
        bincode::serialize(self)
            .map_err(|e| VectorError::SerializationError(e.to_string()))
    }

    /// Get dimension
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Calculate and cache L2 norm
    pub fn compute_norm(&mut self) -> f32 {
        if let Some(norm) = self.norm {
            return norm;
        }

        let norm = match &self.data {
            VectorData::Float32(v) => {
                v.iter().map(|x| x * x).sum::<f32>().sqrt()
            }
            VectorData::Float16(v) => {
                v.iter().map(|x| {
                    let f = x.to_f32();
                    f * f
                }).sum::<f32>().sqrt()
            }
            VectorData::Int8(v) => {
                v.iter().map(|&x| {
                    let f = x as f32;
                    f * f
                }).sum::<f32>().sqrt()
            }
            VectorData::Binary(v) => {
                v.iter().map(|byte| byte.count_ones() as f32).sum::<f32>().sqrt()
            }
        };

        self.norm = Some(norm);
        norm
    }

    /// Get L2 norm (cached if available)
    pub fn norm(&mut self) -> f32 {
        self.compute_norm()
    }

    /// Normalize vector to unit length
    pub fn normalize(&mut self) {
        let norm = self.compute_norm();
        if norm == 0.0 {
            return;
        }

        match &mut self.data {
            VectorData::Float32(v) => {
                for x in v.iter_mut() {
                    *x /= norm;
                }
            }
            VectorData::Float16(v) => {
                for x in v.iter_mut() {
                    *x = f16::from_f32(x.to_f32() / norm);
                }
            }
            VectorData::Int8(_) | VectorData::Binary(_) => {
                // Cannot normalize quantized vectors in place
            }
        }

        self.norm = Some(1.0);
    }

    /// Get subvector
    pub fn subvector(&self, start: usize, len: usize) -> Vec<f32> {
        (start..start + len)
            .map(|i| self.data.get_f32(i).unwrap_or(0.0))
            .collect()
    }

    /// Quantize to int8
    pub fn quantize_i8(&self) -> Self {
        let f32_vec = self.data.to_f32_vec();
        let max_val = f32_vec.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        
        let scale = if max_val > 0.0 { 127.0 / max_val } else { 1.0 };
        
        let quantized: Vec<i8> = f32_vec.iter()
            .map(|&x| (x * scale).round().clamp(-127.0, 127.0) as i8)
            .collect();

        Self {
            dimension: self.dimension,
            data: VectorData::Int8(quantized),
            norm: None,
        }
    }

    /// Quantize to f16
    pub fn quantize_f16(&self) -> Self {
        let f32_vec = self.data.to_f32_vec();
        let quantized: Vec<f16> = f32_vec.iter().map(|&x| f16::from_f32(x)).collect();

        Self {
            dimension: self.dimension,
            data: VectorData::Float16(quantized),
            norm: self.norm,
        }
    }

    /// Binarize vector
    pub fn binarize(&self) -> Self {
        let f32_vec = self.data.to_f32_vec();
        let mut binary = vec![0u8; (f32_vec.len() + 7) / 8];

        for (i, &val) in f32_vec.iter().enumerate() {
            if val > 0.0 {
                binary[i / 8] |= 1 << (i % 8);
            }
        }

        Self {
            dimension: self.dimension,
            data: VectorData::Binary(binary),
            norm: None,
        }
    }
}

impl fmt::Display for Vector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Vector(dim={}, type={:?})", self.dimension, 
            match self.data {
                VectorData::Float32(_) => "f32",
                VectorData::Float16(_) => "f16",
                VectorData::Int8(_) => "i8",
                VectorData::Binary(_) => "binary",
            })
    }
}

/// Distance metrics
#[derive(Copy, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DistanceMetric {
    Cosine,      // 1 - (a·b)/(||a||·||b||)
    Euclidean,   // √(Σ(aᵢ-bᵢ)²)
    DotProduct,  // a·b
    Manhattan,   // Σ|aᵢ-bᵢ|
}

impl DistanceMetric {
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "cosine" => Ok(DistanceMetric::Cosine),
            "euclidean" | "l2" => Ok(DistanceMetric::Euclidean),
            "dot" | "dotproduct" | "dot_product" => Ok(DistanceMetric::DotProduct),
            "manhattan" | "l1" => Ok(DistanceMetric::Manhattan),
            _ => Err(VectorError::InvalidData(format!("Unknown metric: {}", s))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_creation() {
        let v = Vector::from_slice(&[1.0, 2.0, 3.0]);
        assert_eq!(v.dimension(), 3);
    }

    #[test]
    fn test_vector_normalization() {
        let mut v = Vector::from_slice(&[3.0, 4.0]);
        v.normalize();
        assert!((v.norm() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_vector_quantization() {
        let v = Vector::from_slice(&[1.0, -1.0, 0.5, -0.5]);
        let quantized = v.quantize_i8();
        assert_eq!(quantized.dimension(), 4);
    }

    #[test]
    fn test_vector_serialization() {
        let v = Vector::from_slice(&[1.0, 2.0, 3.0]);
        let blob = v.to_blob().unwrap();
        let v2 = Vector::from_blob(&blob).unwrap();
        assert_eq!(v.dimension(), v2.dimension());
    }

    #[test]
    fn test_distance_metric_from_str() {
        assert_eq!(DistanceMetric::from_str("cosine").unwrap(), DistanceMetric::Cosine);
        assert_eq!(DistanceMetric::from_str("euclidean").unwrap(), DistanceMetric::Euclidean);
        assert_eq!(DistanceMetric::from_str("l2").unwrap(), DistanceMetric::Euclidean);
        assert!(DistanceMetric::from_str("invalid").is_err());
    }
}
