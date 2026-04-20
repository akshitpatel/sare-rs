//! Physics transforms (14) — port of `python/sare/transforms/physics_transforms.py`.
//!
//! Each transform matches a symbolic physics equation graph and rewrites it to
//! a solved or simplified form. They follow the same `Transform` trait pattern
//! as algebra/chemistry transforms — `match_graph` detects the pattern,
//! `apply` rewrites the graph with an energy delta.

use super::{MatchContext, Transform, TransformApplication};
use crate::graph::{Attributes, Graph, GraphError};

// ── Shared helpers ────────────────────────────────────────────────────────────

/// Match a physics operator node by label(s) and return a context with "op".
fn match_operator(graph: &Graph, labels: &[&str]) -> Vec<MatchContext> {
    graph
        .nodes()
        .filter(|n| n.kind == "operator" && labels.iter().any(|l| *l == n.label))
        .map(|n| {
            let mut ctx = MatchContext::new();
            ctx.insert("op".into(), n.id);
            ctx
        })
        .collect()
}

/// Collapse operator to a labelled constant node, drop children.
fn rewrite_as_formula(
    graph: &Graph,
    context: &MatchContext,
    label: &str,
    delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let mut next = graph.clone();
    let child_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.target).collect();
    let edge_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    for eid in edge_ids {
        next.remove_edge(eid);
    }
    for cid in child_ids {
        if cid != op_id && next.incoming(cid).is_empty() {
            next.remove_node(cid);
        }
    }
    let node = next
        .get_node_mut(op_id)
        .ok_or(GraphError::MissingNode(op_id))?;
    node.kind = "formula".into();
    node.label = label.into();
    node.attributes = Attributes::new();
    node.uncertainty = 0.0;
    Ok(TransformApplication {
        graph: next,
        estimated_delta: delta,
    })
}

// ── Newton's Second Law ─────────────────────────────────────────────────────

/// `F = m*a` — rewrite force expression into standard form.
#[derive(Debug, Clone, Copy, Default)]
pub struct NewtonSecondLaw;

impl Transform for NewtonSecondLaw {
    fn id(&self) -> &str {
        "newton_second_law"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["F=ma", "force", "newton_second"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "F=m*a", -4.0)
    }
}

// ── Kinematic equations ───────────────────────────────────────────────────────

/// `x = x₀ + v₀t + ½at²`
#[derive(Debug, Clone, Copy, Default)]
pub struct KinematicPosition;

impl Transform for KinematicPosition {
    fn id(&self) -> &str {
        "kinematic_position"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["kinematic_pos", "position_eq", "x=x0+v0t+at2"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "x=x0+v0*t+0.5*a*t^2", -4.0)
    }
}

/// `v = v₀ + at`
#[derive(Debug, Clone, Copy, Default)]
pub struct KinematicVelocity;

impl Transform for KinematicVelocity {
    fn id(&self) -> &str {
        "kinematic_velocity"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["kinematic_vel", "velocity_eq", "v=v0+at"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "v=v0+a*t", -4.0)
    }
}

/// `v² = v₀² + 2a(x−x₀)`
#[derive(Debug, Clone, Copy, Default)]
pub struct KinematicVelocitySquared;

impl Transform for KinematicVelocitySquared {
    fn id(&self) -> &str {
        "kinematic_velocity_sq"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["kinematic_vsq", "v2=v02+2ax"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "v^2=v0^2+2*a*(x-x0)", -4.0)
    }
}

// ── Energy laws ───────────────────────────────────────────────────────────────

/// `KE + PE = const` (conservation of mechanical energy)
#[derive(Debug, Clone, Copy, Default)]
pub struct ConservationOfEnergy;

impl Transform for ConservationOfEnergy {
    fn id(&self) -> &str {
        "conservation_of_energy"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["energy_conserve", "KE+PE=const", "mech_energy"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "KE+PE=const", -5.0)
    }
}

/// `W = ΔKE`
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkEnergyTheorem;

impl Transform for WorkEnergyTheorem {
    fn id(&self) -> &str {
        "work_energy_theorem"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["work_energy", "W=deltaKE", "work_theorem"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "W=delta_KE", -4.0)
    }
}

/// `PE = mgh`
#[derive(Debug, Clone, Copy, Default)]
pub struct GravitationalPotential;

impl Transform for GravitationalPotential {
    fn id(&self) -> &str {
        "gravitational_potential"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["PE=mgh", "grav_potential", "potential_energy"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "PE=m*g*h", -4.0)
    }
}

/// `KE = ½mv²`
#[derive(Debug, Clone, Copy, Default)]
pub struct KineticEnergy;

impl Transform for KineticEnergy {
    fn id(&self) -> &str {
        "kinetic_energy"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["KE=0.5mv2", "kinetic_energy_eq", "ke_eq"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "KE=0.5*m*v^2", -4.0)
    }
}

// ── Force / motion ─────────────────────────────────────────────────────────────

/// `F = GMm/r²` (gravitational force)
#[derive(Debug, Clone, Copy, Default)]
pub struct GravitationalForce;

impl Transform for GravitationalForce {
    fn id(&self) -> &str {
        "gravitational_force"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["F=GMm/r2", "grav_force", "newton_grav"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "F=G*M*m/r^2", -4.0)
    }
}

/// `a = v²/r` (centripetal acceleration)
#[derive(Debug, Clone, Copy, Default)]
pub struct CircularMotion;

impl Transform for CircularMotion {
    fn id(&self) -> &str {
        "circular_motion"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["centripetal", "a=v2/r", "circular_accel"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "a=v^2/r", -4.0)
    }
}

/// `p₁ + p₂ = p₁' + p₂'` (conservation of momentum)
#[derive(Debug, Clone, Copy, Default)]
pub struct MomentumConservation;

impl Transform for MomentumConservation {
    fn id(&self) -> &str {
        "momentum_conservation"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["momentum_conserve", "p1+p2=p1p+p2p", "collision"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "m1*v1+m2*v2=m1*v1p+m2*v2p", -5.0)
    }
}

/// `F = −kx` (Hooke's law)
#[derive(Debug, Clone, Copy, Default)]
pub struct HookesLaw;

impl Transform for HookesLaw {
    fn id(&self) -> &str {
        "hookes_law"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["F=-kx", "hookes_law", "spring_force"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "F=-k*x", -4.0)
    }
}

/// `PV = nRT` (ideal gas — combined with chemistry; pulled into physics too
/// because problems often appear under "physics/thermodynamics")
#[derive(Debug, Clone, Copy, Default)]
pub struct IdealGasThermo;

impl Transform for IdealGasThermo {
    fn id(&self) -> &str {
        "ideal_gas_thermo"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["PV=nRT", "gas_law", "ideal_gas_thermo"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "P*V=n*R*T", -4.0)
    }
}

/// `V = IR` (Ohm's law)
#[derive(Debug, Clone, Copy, Default)]
pub struct OhmsLaw;

impl Transform for OhmsLaw {
    fn id(&self) -> &str {
        "ohms_law"
    }
    fn family(&self) -> &str {
        "physics"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_operator(graph, &["V=IR", "ohms_law", "resistor_eq"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        rewrite_as_formula(graph, context, "V=I*R", -4.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Attributes, Graph};

    fn physics_op(label: &str) -> Graph {
        let mut g = Graph::new();
        g.add_node("operator", label, Attributes::new());
        g
    }

    #[test]
    fn newton_second_law_matches_and_rewrites() {
        let g = physics_op("newton_second");
        let ctxs = NewtonSecondLaw.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = NewtonSecondLaw.apply(&g, &ctxs[0]).unwrap();
        let node = app.graph.nodes().next().unwrap();
        assert_eq!(node.kind, "formula");
        assert_eq!(node.label, "F=m*a");
    }

    #[test]
    fn kinematic_position_rewrites() {
        let g = physics_op("kinematic_pos");
        let ctxs = KinematicPosition.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = KinematicPosition.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(
            app.graph.nodes().next().unwrap().label,
            "x=x0+v0*t+0.5*a*t^2"
        );
    }

    #[test]
    fn ohms_law_rewrites() {
        let g = physics_op("V=IR");
        let ctxs = OhmsLaw.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = OhmsLaw.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "V=I*R");
    }

    #[test]
    fn hookes_law_rewrites() {
        let g = physics_op("spring_force");
        let ctxs = HookesLaw.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = HookesLaw.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "F=-k*x");
    }

    #[test]
    fn unrelated_operator_does_not_match() {
        let g = physics_op("add");
        assert!(NewtonSecondLaw.match_graph(&g).is_empty());
        assert!(OhmsLaw.match_graph(&g).is_empty());
    }
}
