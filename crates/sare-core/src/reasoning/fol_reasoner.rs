use std::collections::{HashSet, VecDeque};

#[derive(Debug, Clone, PartialEq)]
pub struct Universal {
    pub type_: String,
    pub property: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    pub entity: String,
    pub type_: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PropertyFact {
    pub entity: String,
    pub property: String,
    pub value: String,
    pub negated: bool,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConditionalRule {
    pub antecedent: String,
    pub consequent: String,
    pub confidence: f64,
}

#[derive(Debug, Default)]
pub struct FolReasoner {
    pub universals: Vec<Universal>,
    pub instances: Vec<Instance>,
    pub facts: Vec<PropertyFact>,
    pub conditionals: Vec<ConditionalRule>,
}

impl FolReasoner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.universals.clear();
        self.instances.clear();
        self.facts.clear();
        self.conditionals.clear();
    }

    pub fn add_universal(&mut self, type_: &str, property: &str, confidence: f64) {
        let t = type_.to_string();
        let p = property.to_string();
        if !self
            .universals
            .iter()
            .any(|u| u.type_ == t && u.property == p)
        {
            self.universals.push(Universal {
                type_: t,
                property: p,
                confidence,
            });
        }
    }

    pub fn add_instance(&mut self, entity: &str, type_: &str) {
        let e = entity.to_string();
        let t = type_.to_string();
        if !self.instances.iter().any(|i| i.entity == e && i.type_ == t) {
            self.instances.push(Instance {
                entity: e,
                type_: t,
            });
        }
    }

    pub fn add_fact(
        &mut self,
        entity: &str,
        property: &str,
        value: &str,
        negated: bool,
        confidence: f64,
    ) {
        let e = entity.to_string();
        let p = property.to_string();
        let v = value.to_string();
        if !self
            .facts
            .iter()
            .any(|f| f.entity == e && f.property == p && f.value == v && f.negated == negated)
        {
            self.facts.push(PropertyFact {
                entity: e,
                property: p,
                value: v,
                negated,
                confidence,
            });
        }
    }

    pub fn add_conditional(&mut self, antecedent: &str, consequent: &str, confidence: f64) {
        let a = antecedent.to_string();
        let c = consequent.to_string();
        if !self
            .conditionals
            .iter()
            .any(|r| r.antecedent == a && r.consequent == c)
        {
            self.conditionals.push(ConditionalRule {
                antecedent: a,
                consequent: c,
                confidence,
            });
        }
    }

    pub fn query(&self, entity: &str, property: &str) -> Option<bool> {
        let e = entity;
        let p = property;

        for f in &self.facts {
            if f.entity == e && f.property == p {
                return Some(!f.negated);
            }
        }

        for u in &self.universals {
            if u.type_ == e && u.property == p {
                return Some(true);
            }
        }

        let entity_types = self.get_types(e);
        for t in &entity_types {
            for u in &self.universals {
                if &u.type_ == t && u.property == p {
                    return Some(true);
                }
            }
            for f in &self.facts {
                if &f.entity == t && f.property == p && f.negated {
                    return Some(false);
                }
            }
        }

        let inherited = self.inherited_properties(e, 5);
        if inherited.contains(p) {
            return Some(true);
        }

        for cond in &self.conditionals {
            if cond.consequent == p {
                if let Some(true) = self.query(e, &cond.antecedent) {
                    return Some(true);
                }
            }
        }

        None
    }

    pub fn chain(&self, entity: &str, max_depth: usize) -> Vec<String> {
        let e = entity;
        let mut derived = HashSet::new();

        for f in &self.facts {
            if f.entity == e && !f.negated {
                derived.insert(f.property.clone());
            }
        }

        for p in self.inherited_properties(e, max_depth) {
            derived.insert(p);
        }

        let mut changed = true;
        let mut iterations = 0;
        while changed && iterations < max_depth {
            changed = false;
            for cond in &self.conditionals {
                if derived.contains(&cond.antecedent) && !derived.contains(&cond.consequent) {
                    derived.insert(cond.consequent.clone());
                    changed = true;
                }
            }
            iterations += 1;
        }

        let mut sorted: Vec<String> = derived.into_iter().collect();
        sorted.sort();
        sorted
    }

    fn get_types(&self, entity: &str) -> Vec<String> {
        let mut types = HashSet::new();
        let mut queue = VecDeque::new();
        let mut seen = HashSet::new();

        queue.push_back(entity.to_string());
        seen.insert(entity.to_string());

        while let Some(current) = queue.pop_front() {
            for inst in &self.instances {
                if inst.entity == current && !seen.contains(&inst.type_) {
                    types.insert(inst.type_.clone());
                    seen.insert(inst.type_.clone());
                    queue.push_back(inst.type_.clone());
                }
            }
        }

        types.into_iter().collect()
    }

    fn inherited_properties(&self, entity: &str, max_depth: usize) -> HashSet<String> {
        let mut props = HashSet::new();
        let types = self.get_types(entity);
        let mut visited_types: HashSet<String> = HashSet::new();
        let mut queue: Vec<String> = types;
        let mut depth = 0;

        while !queue.is_empty() && depth < max_depth {
            let mut next_queue = Vec::new();
            for t in queue {
                if visited_types.contains(&t) {
                    continue;
                }
                visited_types.insert(t.clone());
                for u in &self.universals {
                    if u.type_ == t {
                        props.insert(u.property.clone());
                        next_queue.push(u.property.clone());
                    }
                }
            }
            queue = next_queue;
            depth += 1;
        }

        props
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fol_chain() {
        let mut reasoner = FolReasoner::new();
        reasoner.add_universal("mammal", "warm_blooded", 1.0);
        reasoner.add_instance("dog", "mammal");

        let res = reasoner.query("dog", "warm_blooded");
        assert_eq!(res, Some(true));

        let chain = reasoner.chain("dog", 5);
        assert!(chain.contains(&"warm_blooded".to_string()));
    }
}
