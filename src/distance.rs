//! Distance computation with SIMD acceleration

use crate::vector::{Vector, DistanceMetric};

/// Compute distance between two vectors
pub fn compute_distance(a: &Vector, b: &Vector, metric: DistanceMetric) -> f32 {
    let a_vec = a.data.to_f32_vec();
    let b_vec = b.data.to_f32_vec();
    
    match metric {
        DistanceMetric::Cosine => cosine_distance(&a_vec, &b_vec),
        DistanceMetric::Euclidean => euclidean_distance(&a_vec, &b_vec),
        DistanceMetric::DotProduct => dot_product(&a_vec, &b_vec),
        DistanceMetric::Manhattan => manhattan_distance(&a_vec, &b_vec),
    }
}

/// Cosine distance with runtime SIMD dispatch
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { cosine_distance_neon(a, b) };
        }
    }
    
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { cosine_distance_avx2(a, b) };
        }
    }
    
    cosine_distance_portable(a, b)
}

/// Portable cosine distance
fn cosine_distance_portable(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    
    if norm_a == 0.0 || norm_b == 0.0 {
        return 1.0;
    }
    
    1.0 - (dot / (norm_a * norm_b))
}

/// ARM NEON implementation
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn cosine_distance_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    
    let chunks = a.len() / 4;
    
    for i in 0..chunks {
        let va = vld1q_f32(a.as_ptr().add(i * 4));
        let vb = vld1q_f32(b.as_ptr().add(i * 4));
        
        let prod = vmulq_f32(va, vb);
        dot += vaddvq_f32(prod);
        
        let sq_a = vmulq_f32(va, va);
        let sq_b = vmulq_f32(vb, vb);
        norm_a += vaddvq_f32(sq_a);
        norm_b += vaddvq_f32(sq_b);
    }
    
    for i in (chunks * 4)..a.len() {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    
    if norm_a == 0.0 || norm_b == 0.0 {
        return 1.0;
    }
    
    1.0 - (dot / (norm_a.sqrt() * norm_b.sqrt()))
}

/// x86 AVX2 implementation
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cosine_distance_avx2(a: &[f32], b: &[f32]) -> f32 {
    cosine_distance_portable(a, b)  // Fallback for now
}

/// Euclidean distance
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

/// Dot product
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Manhattan distance
pub fn manhattan_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_distance() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        let dist = cosine_distance(&a, &b);
        assert!((dist - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_euclidean_distance() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        let dist = euclidean_distance(&a, &b);
        assert!((dist - 5.0).abs() < 1e-6);
    }
}
