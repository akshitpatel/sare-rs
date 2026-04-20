use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct TransformPattern {
    pub sequence: Vec<String>,
    pub frequency: usize,
    pub avg_compression_ratio: f64,
    pub avg_energy_reduction: f64,
}

#[derive(Default)]
pub struct TraceMiner {
    traces: Vec<Vec<String>>,
    energy_traces: Vec<Vec<f64>>,
}

impl TraceMiner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_trace(&mut self, transform_sequence: Vec<String>) {
        self.traces.push(transform_sequence);
        self.energy_traces.push(Vec::new());
    }

    pub fn add_trace_with_energy(
        &mut self,
        transform_sequence: Vec<String>,
        energy_trajectory: Vec<f64>,
    ) {
        self.traces.push(transform_sequence);
        self.energy_traces.push(energy_trajectory);
    }

    pub fn trace_count(&self) -> usize {
        self.traces.len()
    }

    pub fn clear(&mut self) {
        self.traces.clear();
        self.energy_traces.clear();
    }

    pub fn mine(
        &self,
        min_frequency: usize,
        min_length: usize,
        max_length: usize,
    ) -> Vec<TransformPattern> {
        self.mine_with_compression(min_frequency, 0.0, min_length, max_length)
    }

    pub fn mine_with_compression(
        &self,
        min_frequency: usize,
        min_compression: f64,
        min_length: usize,
        max_length: usize,
    ) -> Vec<TransformPattern> {
        let mut occurrences_map: HashMap<Vec<String>, Vec<usize>> = HashMap::new();

        // Extract k-grams from all traces and track their origins to calculate averages
        for (i, trace) in self.traces.iter().enumerate() {
            let trace_len = trace.len();
            for k in min_length..=max_length {
                if trace_len < k {
                    continue;
                }
                for window in trace.windows(k) {
                    occurrences_map.entry(window.to_vec()).or_default().push(i);
                }
            }
        }

        let mut patterns = Vec::new();

        for (sequence, trace_indices) in occurrences_map {
            let frequency = trace_indices.len();
            if frequency < min_frequency {
                continue;
            }

            let mut total_compression = 0.0;
            let mut total_reduction = 0.0;
            let mut valid_energy_counts = 0;

            for &trace_idx in &trace_indices {
                let e_trace = &self.energy_traces[trace_idx];
                if e_trace.len() == self.traces[trace_idx].len() + 1 {
                    // C(P) = OrigSteps (which is K contextually, or trace length, depending on interpretation)
                    // The C++ says "OrigSteps / CompressedSteps". For a macro of length K, replacing it with 1 step means
                    // compression is K / 1 = K. So compression ratio here is roughly sequence.len() f64.
                    // Or if we measure the whole trace before and after:
                    // If we don't have specifics, we can just use K.
                    total_compression += sequence.len() as f64;

                    // This is a naive energy reduction (start vs end). We'd need actual indices to do it perfectly.
                    // For now we estimate by the overall trace's start and end reduction divided by trace length times K.
                    if let (Some(&start_energy), Some(&end_energy)) =
                        (e_trace.first(), e_trace.last())
                    {
                        let avg_step_reduction =
                            (start_energy - end_energy) / (e_trace.len() - 1) as f64;
                        total_reduction += avg_step_reduction * sequence.len() as f64;
                    }
                    valid_energy_counts += 1;
                }
            }

            let avg_compression_ratio = if valid_energy_counts > 0 {
                total_compression / valid_energy_counts as f64
            } else {
                sequence.len() as f64 // Fallback
            };

            let avg_energy_reduction = if valid_energy_counts > 0 {
                total_reduction / valid_energy_counts as f64
            } else {
                0.0
            };

            if avg_compression_ratio >= min_compression {
                patterns.push(TransformPattern {
                    sequence,
                    frequency,
                    avg_compression_ratio,
                    avg_energy_reduction,
                });
            }
        }

        // Sort mostly by frequency then size
        patterns.sort_by(|a, b| {
            b.frequency
                .cmp(&a.frequency)
                .then(b.sequence.len().cmp(&a.sequence.len()))
        });

        patterns
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_miner_finds_frequent_pattern() {
        let mut miner = TraceMiner::new();
        miner.add_trace(vec!["A".into(), "B".into(), "C".into(), "D".into()]);
        miner.add_trace(vec!["X".into(), "A".into(), "B".into(), "C".into()]);
        miner.add_trace(vec!["A".into(), "B".into(), "Y".into()]);

        let patterns = miner.mine(2, 2, 3);

        let ab = patterns
            .iter()
            .find(|p| p.sequence == vec!["A", "B"])
            .unwrap();
        assert_eq!(ab.frequency, 3);

        let abc = patterns
            .iter()
            .find(|p| p.sequence == vec!["A", "B", "C"])
            .unwrap();
        assert_eq!(abc.frequency, 2);
    }
}
