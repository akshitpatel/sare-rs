//! Symbol grounding — 64 physics, chemistry, and math concepts grounded to
//! structural definitions, following `python/sare/world/toy_physics.py`.
//!
//! Each `GroundedConcept` maps a human-readable label to a typed definition
//! with a domain tag and a canonical operator/variable form.  The registry is
//! used by the Orchestrator when evaluating whether a solved graph has any
//! real-world meaning beyond pure symbolic manipulation.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ── Core types ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GroundedConcept {
    pub label: String,
    pub domain: GroundingDomain,
    /// Canonical expression form (e.g. "F = m * a")
    pub canonical: String,
    /// One-line English meaning
    pub meaning: String,
    /// Variables involved (for ZPD matching)
    pub variables: Vec<String>,
    /// Grounding type: physical measurement, law, identity, etc.
    pub kind: GroundingKind,
    /// Confidence that this grounding is empirically verified [0,1]
    pub confidence: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GroundingDomain {
    Physics,
    Chemistry,
    Mathematics,
    Logic,
    Technology,
}

impl GroundingDomain {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Physics => "physics",
            Self::Chemistry => "chemistry",
            Self::Mathematics => "mathematics",
            Self::Logic => "logic",
            Self::Technology => "technology",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroundingKind {
    Law,
    Definition,
    Identity,
    Measurement,
    Analogy,
}

// ── GroundingRegistry ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct GroundingRegistry {
    concepts: Vec<GroundedConcept>,
    by_label: HashMap<String, usize>,
}

impl Default for GroundingRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl GroundingRegistry {
    pub fn new() -> Self {
        let concepts = build_concepts();
        let by_label = concepts
            .iter()
            .enumerate()
            .map(|(i, c)| (c.label.clone(), i))
            .collect();
        Self { concepts, by_label }
    }

    pub fn len(&self) -> usize {
        self.concepts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.concepts.is_empty()
    }

    pub fn get(&self, label: &str) -> Option<&GroundedConcept> {
        self.by_label.get(label).map(|&i| &self.concepts[i])
    }

    pub fn by_domain(&self, domain: GroundingDomain) -> Vec<&GroundedConcept> {
        self.concepts
            .iter()
            .filter(|c| c.domain == domain)
            .collect()
    }

    pub fn all(&self) -> &[GroundedConcept] {
        &self.concepts
    }

    /// Match `transform_id` against grounded concept variables — returns the
    /// concept if the transform corresponds to a known physical law.
    pub fn concept_for_transform(&self, transform_id: &str) -> Option<&GroundedConcept> {
        self.concepts.iter().find(|c| {
            transform_id.contains(c.label.to_lowercase().replace(' ', "_").as_str())
                || c.variables
                    .iter()
                    .any(|v| transform_id.contains(v.as_str()))
        })
    }

    pub fn stats(&self) -> GroundingStats {
        let physics = self.by_domain(GroundingDomain::Physics).len();
        let chemistry = self.by_domain(GroundingDomain::Chemistry).len();
        let mathematics = self.by_domain(GroundingDomain::Mathematics).len();
        let logic = self.by_domain(GroundingDomain::Logic).len();
        let technology = self.by_domain(GroundingDomain::Technology).len();
        let verified = self.concepts.iter().filter(|c| c.confidence >= 0.8).count();
        GroundingStats {
            total: self.concepts.len(),
            physics,
            chemistry,
            mathematics,
            logic,
            technology,
            verified,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundingStats {
    pub total: usize,
    pub physics: usize,
    pub chemistry: usize,
    pub mathematics: usize,
    pub logic: usize,
    pub technology: usize,
    pub verified: usize,
}

// ── 64 concept definitions ─────────────────────────────────────────────────────

fn c(
    label: &str,
    domain: GroundingDomain,
    canonical: &str,
    meaning: &str,
    vars: &[&str],
    kind: GroundingKind,
    confidence: f64,
) -> GroundedConcept {
    GroundedConcept {
        label: label.to_string(),
        domain,
        canonical: canonical.to_string(),
        meaning: meaning.to_string(),
        variables: vars.iter().map(|s| s.to_string()).collect(),
        kind,
        confidence,
    }
}

fn build_concepts() -> Vec<GroundedConcept> {
    use GroundingDomain::*;
    use GroundingKind::*;

    vec![
        // ── Physics (17 verified laws + 8 analogy) ───────────────────────────
        c(
            "newton_second_law",
            Physics,
            "F = m * a",
            "Net force equals mass times acceleration",
            &["F", "m", "a"],
            Law,
            1.0,
        ),
        c(
            "kinematic_position",
            Physics,
            "x = x0 + v * t",
            "Position is initial position plus velocity times time",
            &["x", "x0", "v", "t"],
            Law,
            1.0,
        ),
        c(
            "kinematic_velocity",
            Physics,
            "v = v0 + a * t",
            "Velocity is initial velocity plus acceleration times time",
            &["v", "v0", "a", "t"],
            Law,
            1.0,
        ),
        c(
            "kinematic_velocity_squared",
            Physics,
            "v^2 = v0^2 + 2 * a * x",
            "Velocity squared for constant acceleration",
            &["v", "v0", "a", "x"],
            Law,
            1.0,
        ),
        c(
            "conservation_of_energy",
            Physics,
            "KE + PE = E_total",
            "Total mechanical energy is conserved",
            &["KE", "PE", "E_total"],
            Law,
            1.0,
        ),
        c(
            "work_energy_theorem",
            Physics,
            "W = delta_KE",
            "Work done equals change in kinetic energy",
            &["W", "KE"],
            Law,
            1.0,
        ),
        c(
            "gravitational_potential",
            Physics,
            "PE = m * g * h",
            "Potential energy equals mass times gravity times height",
            &["PE", "m", "g", "h"],
            Law,
            1.0,
        ),
        c(
            "kinetic_energy",
            Physics,
            "KE = 0.5 * m * v^2",
            "Kinetic energy is half mass times velocity squared",
            &["KE", "m", "v"],
            Definition,
            1.0,
        ),
        c(
            "gravitational_force",
            Physics,
            "F_g = G * m1 * m2 / r^2",
            "Gravitational force between two masses",
            &["F_g", "G", "m1", "m2", "r"],
            Law,
            1.0,
        ),
        c(
            "circular_motion_centripetal",
            Physics,
            "a_c = v^2 / r",
            "Centripetal acceleration equals velocity squared over radius",
            &["a_c", "v", "r"],
            Definition,
            1.0,
        ),
        c(
            "momentum_conservation",
            Physics,
            "p = m * v",
            "Momentum is mass times velocity",
            &["p", "m", "v"],
            Law,
            1.0,
        ),
        c(
            "hookes_law",
            Physics,
            "F = -k * x",
            "Spring force is proportional to displacement",
            &["F", "k", "x"],
            Law,
            1.0,
        ),
        c(
            "ideal_gas_thermo",
            Physics,
            "P * V = n * R * T",
            "Ideal gas law relating pressure, volume, temperature",
            &["P", "V", "n", "R", "T"],
            Law,
            1.0,
        ),
        c(
            "ohms_law",
            Physics,
            "V = I * R",
            "Voltage equals current times resistance",
            &["V", "I", "R"],
            Law,
            1.0,
        ),
        c(
            "wave_speed",
            Physics,
            "v = f * lambda",
            "Wave speed equals frequency times wavelength",
            &["v", "f", "lambda"],
            Definition,
            1.0,
        ),
        c(
            "snells_law",
            Physics,
            "n1 * sin_theta1 = n2 * sin_theta2",
            "Refraction law for light at interface",
            &["n1", "n2", "theta1", "theta2"],
            Law,
            1.0,
        ),
        c(
            "power_definition",
            Physics,
            "P = W / t",
            "Power is work done per unit time",
            &["P", "W", "t"],
            Definition,
            1.0,
        ),
        // Analogy concepts
        c(
            "field_force_analogy",
            Physics,
            "F = q * E",
            "Electric field force analogous to gravitational force",
            &["F", "q", "E"],
            Analogy,
            0.85,
        ),
        c(
            "pressure_depth",
            Physics,
            "P = rho * g * h",
            "Fluid pressure increases with depth",
            &["P", "rho", "g", "h"],
            Law,
            0.95,
        ),
        c(
            "torque_definition",
            Physics,
            "tau = r * F * sin_theta",
            "Torque is the cross product of radius and force",
            &["tau", "r", "F", "theta"],
            Definition,
            0.95,
        ),
        c(
            "angular_momentum",
            Physics,
            "L = I * omega",
            "Angular momentum is moment of inertia times angular velocity",
            &["L", "I", "omega"],
            Law,
            0.95,
        ),
        c(
            "thermal_expansion",
            Physics,
            "delta_L = alpha * L * delta_T",
            "Linear expansion due to temperature change",
            &["delta_L", "alpha", "L", "delta_T"],
            Law,
            0.9,
        ),
        c(
            "doppler_effect",
            Physics,
            "f_obs = f * (v + v_obs) / (v + v_src)",
            "Observed frequency shift due to relative motion",
            &["f_obs", "f", "v", "v_obs", "v_src"],
            Law,
            0.9,
        ),
        c(
            "buoyancy_force",
            Physics,
            "F_b = rho * g * V",
            "Buoyant force equals weight of displaced fluid",
            &["F_b", "rho", "g", "V"],
            Law,
            0.95,
        ),
        c(
            "entropy_definition",
            Physics,
            "delta_S = Q / T",
            "Entropy change is heat divided by temperature",
            &["delta_S", "Q", "T"],
            Definition,
            0.85,
        ),
        // ── Chemistry (15 concepts) ────────────────────────────────────────────
        c(
            "ideal_gas_pv_nrt",
            Chemistry,
            "P * V = n * R * T",
            "Ideal gas law for chemical systems",
            &["P", "V", "n", "R", "T"],
            Law,
            1.0,
        ),
        c(
            "stoichiometry_ratio",
            Chemistry,
            "moles_A / moles_B = coeff_A / coeff_B",
            "Stoichiometric mole ratios from balanced equation",
            &["moles_A", "moles_B", "coeff_A", "coeff_B"],
            Definition,
            1.0,
        ),
        c(
            "avogadro_number",
            Chemistry,
            "N = n * N_A",
            "Number of particles equals moles times Avogadro constant",
            &["N", "n", "N_A"],
            Definition,
            1.0,
        ),
        c(
            "molar_mass_relation",
            Chemistry,
            "n = m / M",
            "Moles equals mass over molar mass",
            &["n", "m", "M"],
            Definition,
            1.0,
        ),
        c(
            "ph_definition",
            Chemistry,
            "pH = -log10(H_plus)",
            "pH is negative log of hydrogen ion concentration",
            &["pH", "H_plus"],
            Definition,
            1.0,
        ),
        c(
            "gibbs_free_energy",
            Chemistry,
            "delta_G = delta_H - T * delta_S",
            "Gibbs free energy determines spontaneity",
            &["delta_G", "delta_H", "delta_S", "T"],
            Definition,
            1.0,
        ),
        c(
            "conservation_of_mass",
            Chemistry,
            "reactants_mass = products_mass",
            "Total mass is conserved in chemical reactions",
            &["reactants_mass", "products_mass"],
            Law,
            1.0,
        ),
        c(
            "arrhenius_equation",
            Chemistry,
            "k = A * exp(-Ea / R * T)",
            "Reaction rate constant as function of temperature",
            &["k", "A", "Ea", "R", "T"],
            Law,
            0.95,
        ),
        c(
            "henderson_hasselbalch",
            Chemistry,
            "pH = pKa + log(A / HA)",
            "Buffer pH as function of pKa and concentration ratio",
            &["pH", "pKa", "A", "HA"],
            Definition,
            0.95,
        ),
        c(
            "ideal_solution_raoult",
            Chemistry,
            "P_i = x_i * P_i_star",
            "Partial pressure proportional to mole fraction",
            &["P_i", "x_i", "P_i_star"],
            Law,
            0.9,
        ),
        c(
            "electronegativity_bond",
            Chemistry,
            "delta_EN = EN_A - EN_B",
            "Bond polarity from electronegativity difference",
            &["delta_EN", "EN_A", "EN_B"],
            Definition,
            0.85,
        ),
        c(
            "colligative_boiling",
            Chemistry,
            "delta_Tb = Kb * m",
            "Boiling point elevation from solute molality",
            &["delta_Tb", "Kb", "m"],
            Law,
            0.9,
        ),
        c(
            "reaction_quotient",
            Chemistry,
            "Q = products / reactants",
            "Reaction quotient compares to equilibrium constant",
            &["Q", "products", "reactants"],
            Definition,
            0.9,
        ),
        c(
            "faraday_electrolysis",
            Chemistry,
            "m = Q * M / n * F",
            "Mass deposited in electrolysis via Faraday constant",
            &["m", "Q", "M", "n", "F"],
            Law,
            0.9,
        ),
        c(
            "clausius_clapeyron",
            Chemistry,
            "ln(P2/P1) = -delta_H / R * (1/T2 - 1/T1)",
            "Vapor pressure change with temperature",
            &["P1", "P2", "delta_H", "R", "T1", "T2"],
            Law,
            0.85,
        ),
        // ── Mathematics (17 concepts) ──────────────────────────────────────────
        c(
            "additive_identity",
            Mathematics,
            "x + 0 = x",
            "Adding zero leaves a value unchanged",
            &["x"],
            Identity,
            1.0,
        ),
        c(
            "multiplicative_identity",
            Mathematics,
            "x * 1 = x",
            "Multiplying by one leaves a value unchanged",
            &["x"],
            Identity,
            1.0,
        ),
        c(
            "multiplicative_zero",
            Mathematics,
            "x * 0 = 0",
            "Any value times zero is zero",
            &["x"],
            Identity,
            1.0,
        ),
        c(
            "double_negation",
            Mathematics,
            "not not x = x",
            "Double negation eliminates itself",
            &["x"],
            Identity,
            1.0,
        ),
        c(
            "subtractive_self",
            Mathematics,
            "x - x = 0",
            "A value minus itself is zero",
            &["x"],
            Identity,
            1.0,
        ),
        c(
            "divisive_self",
            Mathematics,
            "x / x = 1",
            "A value divided by itself is one",
            &["x"],
            Identity,
            1.0,
        ),
        c(
            "distributive_law",
            Mathematics,
            "a * (b + c) = a * b + a * c",
            "Multiplication distributes over addition",
            &["a", "b", "c"],
            Law,
            1.0,
        ),
        c(
            "commutative_addition",
            Mathematics,
            "a + b = b + a",
            "Order of addition does not matter",
            &["a", "b"],
            Law,
            1.0,
        ),
        c(
            "commutative_multiplication",
            Mathematics,
            "a * b = b * a",
            "Order of multiplication does not matter",
            &["a", "b"],
            Law,
            1.0,
        ),
        c(
            "associative_addition",
            Mathematics,
            "(a + b) + c = a + (b + c)",
            "Grouping of addition does not matter",
            &["a", "b", "c"],
            Law,
            1.0,
        ),
        c(
            "difference_of_squares",
            Mathematics,
            "a^2 - b^2 = (a+b)*(a-b)",
            "Factorisation of a difference of squares",
            &["a", "b"],
            Identity,
            1.0,
        ),
        c(
            "quadratic_formula",
            Mathematics,
            "x = (-b +/- sqrt(b^2 - 4*a*c)) / (2*a)",
            "Roots of a quadratic equation",
            &["x", "a", "b", "c"],
            Definition,
            1.0,
        ),
        c(
            "pythagorean_theorem",
            Mathematics,
            "a^2 + b^2 = c^2",
            "Relationship of sides in a right triangle",
            &["a", "b", "c"],
            Law,
            1.0,
        ),
        c(
            "eulers_formula",
            Mathematics,
            "e^(i*pi) + 1 = 0",
            "Fundamental relation linking five constants",
            &["e", "i", "pi"],
            Identity,
            1.0,
        ),
        c(
            "binomial_expansion",
            Mathematics,
            "(a+b)^2 = a^2 + 2*a*b + b^2",
            "Expansion of a squared binomial",
            &["a", "b"],
            Identity,
            1.0,
        ),
        c(
            "log_product_rule",
            Mathematics,
            "log(a*b) = log(a) + log(b)",
            "Logarithm of a product is sum of logarithms",
            &["a", "b"],
            Law,
            1.0,
        ),
        c(
            "fraction_simplify",
            Mathematics,
            "(a*b)/(a*c) = b/c",
            "Common factors cancel in fractions",
            &["a", "b", "c"],
            Identity,
            1.0,
        ),
        // ── Logic (5 concepts) ────────────────────────────────────────────────
        c(
            "de_morgan_and",
            Logic,
            "not(A and B) = not_A or not_B",
            "Negation of conjunction distributes",
            &["A", "B"],
            Law,
            1.0,
        ),
        c(
            "de_morgan_or",
            Logic,
            "not(A or B) = not_A and not_B",
            "Negation of disjunction distributes",
            &["A", "B"],
            Law,
            1.0,
        ),
        c(
            "modus_ponens",
            Logic,
            "if A then B; A; therefore B",
            "From A→B and A, conclude B",
            &["A", "B"],
            Law,
            1.0,
        ),
        c(
            "contrapositive",
            Logic,
            "A -> B ≡ not_B -> not_A",
            "A conditional and its contrapositive are equivalent",
            &["A", "B"],
            Identity,
            1.0,
        ),
        c(
            "excluded_middle",
            Logic,
            "A or not_A = True",
            "Every proposition is either true or false",
            &["A"],
            Law,
            1.0,
        ),
        // ── Technology (2 concepts) ────────────────────────────────────────────
        c(
            "shannon_entropy",
            Technology,
            "H = -sum(p * log2(p))",
            "Information entropy measures uncertainty",
            &["H", "p"],
            Definition,
            1.0,
        ),
        c(
            "big_o_addition",
            Technology,
            "O(f + g) = O(max(f, g))",
            "Addition of complexities takes the dominant term",
            &["f", "g"],
            Law,
            0.9,
        ),
    ]
}

// ── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_has_64_concepts() {
        let reg = GroundingRegistry::new();
        assert_eq!(reg.len(), 64, "expected exactly 64 grounded concepts");
    }

    #[test]
    fn physics_domain_at_least_17_verified() {
        let reg = GroundingRegistry::new();
        let phys = reg.by_domain(GroundingDomain::Physics);
        let verified = phys.iter().filter(|c| c.confidence >= 1.0).count();
        assert!(
            verified >= 17,
            "expected ≥17 fully-verified physics concepts, got {verified}"
        );
    }

    #[test]
    fn get_by_label() {
        let reg = GroundingRegistry::new();
        let c = reg.get("newton_second_law").unwrap();
        assert_eq!(c.canonical, "F = m * a");
        assert_eq!(c.domain, GroundingDomain::Physics);
    }

    #[test]
    fn stats_total_matches_len() {
        let reg = GroundingRegistry::new();
        let stats = reg.stats();
        assert_eq!(stats.total, reg.len());
        assert_eq!(
            stats.physics + stats.chemistry + stats.mathematics + stats.logic + stats.technology,
            reg.len()
        );
    }
}
