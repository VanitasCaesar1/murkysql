/// Performance profiling utilities for murkysql
/// 
/// This module provides tools for profiling memory usage, query latency,
/// and throughput characteristics of the vector search engine.

use std::time::{Duration, Instant};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct ProfileResult {
    pub operation: String,
    pub duration: Duration,
    pub memory_delta: Option<i64>,
    pub throughput: Option<f64>,
}

pub struct Profiler {
    results: Vec<ProfileResult>,
    start_time: Option<Instant>,
    current_operation: Option<String>,
}

impl Profiler {
    pub fn new() -> Self {
        Self {
            results: Vec::new(),
            start_time: None,
            current_operation: None,
        }
    }
    
    pub fn start(&mut self, operation: &str) {
        self.current_operation = Some(operation.to_string());
        self.start_time = Some(Instant::now());
    }
    
    pub fn stop(&mut self) -> Option<Duration> {
        if let (Some(start), Some(op)) = (self.start_time, self.current_operation.take()) {
            let duration = start.elapsed();
            self.results.push(ProfileResult {
                operation: op,
                duration,
                memory_delta: None,
                throughput: None,
            });
            self.start_time = None;
            Some(duration)
        } else {
            None
        }
    }
    
    pub fn record(&mut self, operation: &str, duration: Duration, throughput: Option<f64>) {
        self.results.push(ProfileResult {
            operation: operation.to_string(),
            duration,
            memory_delta: None,
            throughput,
        });
    }
    
    pub fn results(&self) -> &[ProfileResult] {
        &self.results
    }
    
    pub fn summary(&self) -> HashMap<String, ProfileStats> {
        let mut stats: HashMap<String, Vec<Duration>> = HashMap::new();
        
        for result in &self.results {
            stats.entry(result.operation.clone())
                .or_insert_with(Vec::new)
                .push(result.duration);
        }
        
        stats.into_iter()
            .map(|(op, durations)| {
                let total: Duration = durations.iter().sum();
                let count = durations.len();
                let avg = total / count as u32;
                let min = durations.iter().min().copied().unwrap_or_default();
                let max = durations.iter().max().copied().unwrap_or_default();
                
                (op, ProfileStats {
                    count,
                    total,
                    avg,
                    min,
                    max,
                })
            })
            .collect()
    }
    
    pub fn print_summary(&self) {
        println!("\n=== Performance Profile Summary ===\n");
        
        let summary = self.summary();
        let mut ops: Vec<_> = summary.iter().collect();
        ops.sort_by_key(|(op, _)| *op);
        
        for (operation, stats) in ops {
            println!("Operation: {}", operation);
            println!("  Count:   {}", stats.count);
            println!("  Total:   {:?}", stats.total);
            println!("  Average: {:?}", stats.avg);
            println!("  Min:     {:?}", stats.min);
            println!("  Max:     {:?}", stats.max);
            println!();
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProfileStats {
    pub count: usize,
    pub total: Duration,
    pub avg: Duration,
    pub min: Duration,
    pub max: Duration,
}

/// Macro for easy profiling of code blocks
#[macro_export]
macro_rules! profile {
    ($profiler:expr, $name:expr, $code:block) => {{
        $profiler.start($name);
        let result = $code;
        $profiler.stop();
        result
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    
    #[test]
    fn test_profiler() {
        let mut profiler = Profiler::new();
        
        profiler.start("test_op");
        thread::sleep(Duration::from_millis(10));
        profiler.stop();
        
        let results = profiler.results();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].operation, "test_op");
        assert!(results[0].duration >= Duration::from_millis(10));
    }
    
    #[test]
    fn test_profiler_summary() {
        let mut profiler = Profiler::new();
        
        for _ in 0..3 {
            profiler.start("op1");
            thread::sleep(Duration::from_millis(5));
            profiler.stop();
        }
        
        let summary = profiler.summary();
        assert_eq!(summary.len(), 1);
        
        let stats = summary.get("op1").unwrap();
        assert_eq!(stats.count, 3);
    }
}
