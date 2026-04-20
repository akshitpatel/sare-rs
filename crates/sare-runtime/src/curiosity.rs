use std::collections::HashMap;

const MIN_WEIGHT: f64 = 0.02;
const FUZZY_FLOOR: f64 = 0.005;

pub struct MultiTaskScheduler {
    domain_targets: HashMap<String, f64>,
    priority_boost: HashMap<String, f64>,
}

impl Default for MultiTaskScheduler {
    fn default() -> Self {
        let mut domain_targets = HashMap::new();
        domain_targets.insert("code".into(), 0.95);
        domain_targets.insert("logic".into(), 0.99);
        domain_targets.insert("logic_basics".into(), 0.99);
        domain_targets.insert("propositional".into(), 0.99);
        domain_targets.insert("set_theory".into(), 0.99);
        domain_targets.insert("mathematics".into(), 0.95);
        domain_targets.insert("algebra".into(), 0.95);
        domain_targets.insert("arithmetic".into(), 0.95);
        domain_targets.insert("factoring".into(), 0.90);
        domain_targets.insert("reasoning".into(), 0.95);
        domain_targets.insert("distribution".into(), 0.90);
        domain_targets.insert("calculus".into(), 0.90);
        domain_targets.insert("trigonometry".into(), 0.90);
        domain_targets.insert("boolean_algebra".into(), 0.95);
        domain_targets.insert("number_theory".into(), 0.90);
        domain_targets.insert("combinatorics".into(), 0.85);
        domain_targets.insert("probability".into(), 0.85);

        domain_targets.insert("chemistry".into(), 0.55);
        domain_targets.insert("physics".into(), 0.55);
        domain_targets.insert("science".into(), 0.55);
        domain_targets.insert("math".into(), 0.90);
        domain_targets.insert("word_problems".into(), 0.70);
        domain_targets.insert("planning".into(), 0.80);

        domain_targets.insert("commonsense".into(), 0.0);
        domain_targets.insert("technology".into(), 0.0);
        domain_targets.insert("biology".into(), 0.0);
        domain_targets.insert("geography".into(), 0.0);
        domain_targets.insert("history".into(), 0.0);
        domain_targets.insert("general".into(), 0.0);

        let mut priority_boost = HashMap::new();
        priority_boost.insert("code".into(), 8.0);
        priority_boost.insert("logic".into(), 8.0);
        priority_boost.insert("logic_basics".into(), 4.0);
        priority_boost.insert("propositional".into(), 4.0);
        priority_boost.insert("set_theory".into(), 3.0);
        priority_boost.insert("reasoning".into(), 3.0);
        priority_boost.insert("algebra".into(), 2.0);
        priority_boost.insert("arithmetic".into(), 2.0);
        priority_boost.insert("mathematics".into(), 2.0);

        Self {
            domain_targets,
            priority_boost,
        }
    }
}

impl MultiTaskScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn allocate_batch(
        &self,
        live_rates: &HashMap<String, f64>,
        total_budget: usize,
    ) -> HashMap<String, usize> {
        let mut weights: HashMap<String, f64> = HashMap::new();
        let mut all_domains: std::collections::HashSet<String> =
            self.domain_targets.keys().cloned().collect();
        for d in live_rates.keys() {
            all_domains.insert(d.clone());
        }

        for domain in all_domains {
            let target = self.domain_targets.get(&domain).copied().unwrap_or(0.60);
            let current = live_rates.get(&domain).copied().unwrap_or(0.0);

            let mut gap = (target - current).max(0.0);

            if target <= 0.0 {
                weights.insert(domain, FUZZY_FLOOR);
                continue;
            }

            if current < 0.10 {
                gap *= 3.0;
            } else if current < 0.30 {
                gap *= 1.5;
            }

            let mut base = MIN_WEIGHT.max(gap);
            let boost = self.priority_boost.get(&domain).copied().unwrap_or(1.0);

            if boost > 1.0 {
                base = (base * boost).max(0.10 * boost);
            }

            weights.insert(domain, base);
        }

        let total_weight: f64 = weights.values().sum();
        let total_weight = if total_weight > 0.0 {
            total_weight
        } else {
            1.0
        };

        let mut alloc = HashMap::new();
        for (d, w) in &weights {
            if *w <= 0.0 {
                continue;
            }
            let raw = (total_budget as f64 * w / total_weight) as usize;
            let target = self.domain_targets.get(d).copied().unwrap_or(0.60);
            let is_fuzzy = target <= 0.0;

            let amount = if is_fuzzy { raw } else { raw.max(1) };

            if amount > 0 {
                alloc.insert(d.clone(), amount);
            }
        }

        let alloc_total: usize = alloc.values().sum();

        // Capping to total_budget if it exceeded
        if alloc_total > total_budget {
            let mut _current_alloc_total: usize = 0;
            let mut new_alloc = HashMap::new();

            // Sort to ensure deterministic reduction starting from most allocated
            let mut sorted_keys: Vec<_> = alloc.keys().cloned().collect();
            sorted_keys.sort_by(|a, b| alloc[b].cmp(&alloc[a]).then_with(|| a.cmp(b)));

            let factor = total_budget as f64 / alloc_total as f64;

            for d in sorted_keys {
                let v = alloc[&d];
                if _current_alloc_total < total_budget {
                    let mut reduced = (v as f64 * factor) as usize;
                    let target = self.domain_targets.get(&d).copied().unwrap_or(0.60);
                    if target > 0.0 && reduced == 0 {
                        reduced = 1;
                    }
                    if _current_alloc_total + reduced > total_budget {
                        reduced = total_budget - _current_alloc_total;
                    }
                    if reduced > 0 {
                        new_alloc.insert(d, reduced);
                        _current_alloc_total += reduced;
                    }
                }
            }
            alloc = new_alloc;
        }

        alloc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_allocates_heavy_to_weak_priority_domains() {
        let scheduler = MultiTaskScheduler::new();
        let mut live_rates = HashMap::new();
        live_rates.insert("logic".into(), 0.1);
        live_rates.insert("algebra".into(), 0.90);
        live_rates.insert("commonsense".into(), 0.5);

        // Use budget 100 to ensure distinct split amongst all 30 available empty domains
        let batch = scheduler.allocate_batch(&live_rates, 100);

        let logic_count = *batch.get("logic").unwrap_or(&0);
        let alg_count = *batch.get("algebra").unwrap_or(&0);
        let cs_count = *batch.get("commonsense").unwrap_or(&0);

        assert!(logic_count > alg_count);
        assert!(cs_count <= 1);
    }
}
