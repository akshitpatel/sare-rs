use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

pub type NodeId = u64;
pub type EdgeId = u64;
pub type Attributes = BTreeMap<String, String>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub kind: String,
    pub label: String,
    pub attributes: Attributes,
    pub uncertainty: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Edge {
    pub id: EdgeId,
    pub source: NodeId,
    pub target: NodeId,
    pub relationship: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct GraphData {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GraphError {
    #[error("node {0} already exists")]
    DuplicateNodeId(NodeId),
    #[error("edge {0} already exists")]
    DuplicateEdgeId(EdgeId),
    #[error("node {0} does not exist")]
    MissingNode(NodeId),
    #[error("invalid operation: {0}")]
    InvalidOperation(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    nodes: BTreeMap<NodeId, Node>,
    edges: BTreeMap<EdgeId, Edge>,
    outgoing: BTreeMap<NodeId, BTreeSet<EdgeId>>,
    incoming: BTreeMap<NodeId, BTreeSet<EdgeId>>,
    next_node_id: NodeId,
    next_edge_id: EdgeId,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            edges: BTreeMap::new(),
            outgoing: BTreeMap::new(),
            incoming: BTreeMap::new(),
            next_node_id: 1,
            next_edge_id: 1,
        }
    }

    pub fn from_data(data: GraphData) -> Result<Self, GraphError> {
        let mut graph = Self::new();

        for node in data.nodes {
            graph.insert_node(node)?;
        }

        for edge in data.edges {
            graph.insert_edge(edge)?;
        }

        Ok(graph)
    }

    pub fn to_data(&self) -> GraphData {
        GraphData {
            nodes: self.nodes.values().cloned().collect(),
            edges: self.edges.values().cloned().collect(),
        }
    }

    pub fn add_node(
        &mut self,
        kind: impl Into<String>,
        label: impl Into<String>,
        attributes: Attributes,
    ) -> NodeId {
        let id = self.next_node_id;
        self.next_node_id += 1;

        let node = Node {
            id,
            kind: kind.into(),
            label: label.into(),
            attributes,
            uncertainty: 0.0,
        };

        self.nodes.insert(id, node);
        self.outgoing.entry(id).or_default();
        self.incoming.entry(id).or_default();
        id
    }

    pub fn insert_node(&mut self, node: Node) -> Result<(), GraphError> {
        if self.nodes.contains_key(&node.id) {
            return Err(GraphError::DuplicateNodeId(node.id));
        }

        self.next_node_id = self.next_node_id.max(node.id.saturating_add(1));
        self.outgoing.entry(node.id).or_default();
        self.incoming.entry(node.id).or_default();
        self.nodes.insert(node.id, node);
        Ok(())
    }

    pub fn add_edge(
        &mut self,
        source: NodeId,
        target: NodeId,
        relationship: impl Into<String>,
    ) -> Result<EdgeId, GraphError> {
        if !self.nodes.contains_key(&source) {
            return Err(GraphError::MissingNode(source));
        }

        if !self.nodes.contains_key(&target) {
            return Err(GraphError::MissingNode(target));
        }

        let id = self.next_edge_id;
        self.next_edge_id += 1;

        let edge = Edge {
            id,
            source,
            target,
            relationship: relationship.into(),
        };

        self.insert_edge(edge)?;
        Ok(id)
    }

    pub fn insert_edge(&mut self, edge: Edge) -> Result<(), GraphError> {
        if self.edges.contains_key(&edge.id) {
            return Err(GraphError::DuplicateEdgeId(edge.id));
        }

        if !self.nodes.contains_key(&edge.source) {
            return Err(GraphError::MissingNode(edge.source));
        }

        if !self.nodes.contains_key(&edge.target) {
            return Err(GraphError::MissingNode(edge.target));
        }

        self.next_edge_id = self.next_edge_id.max(edge.id.saturating_add(1));
        self.outgoing
            .entry(edge.source)
            .or_default()
            .insert(edge.id);
        self.incoming
            .entry(edge.target)
            .or_default()
            .insert(edge.id);
        self.edges.insert(edge.id, edge);
        Ok(())
    }

    pub fn remove_node(&mut self, node_id: NodeId) -> bool {
        if !self.nodes.contains_key(&node_id) {
            return false;
        }

        let mut connected_edges: Vec<EdgeId> = self
            .outgoing
            .get(&node_id)
            .into_iter()
            .flat_map(|ids| ids.iter().copied())
            .chain(
                self.incoming
                    .get(&node_id)
                    .into_iter()
                    .flat_map(|ids| ids.iter().copied()),
            )
            .collect();

        connected_edges.sort_unstable();
        connected_edges.dedup();

        for edge_id in connected_edges {
            self.remove_edge(edge_id);
        }

        self.outgoing.remove(&node_id);
        self.incoming.remove(&node_id);
        self.nodes.remove(&node_id);
        true
    }

    pub fn remove_edge(&mut self, edge_id: EdgeId) -> bool {
        let Some(edge) = self.edges.remove(&edge_id) else {
            return false;
        };

        if let Some(ids) = self.outgoing.get_mut(&edge.source) {
            ids.remove(&edge_id);
        }

        if let Some(ids) = self.incoming.get_mut(&edge.target) {
            ids.remove(&edge_id);
        }

        true
    }

    pub fn get_node(&self, node_id: NodeId) -> Option<&Node> {
        self.nodes.get(&node_id)
    }

    pub fn get_node_mut(&mut self, node_id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(&node_id)
    }

    pub fn get_edge(&self, edge_id: EdgeId) -> Option<&Edge> {
        self.edges.get(&edge_id)
    }

    pub fn contains_node(&self, node_id: NodeId) -> bool {
        self.nodes.contains_key(&node_id)
    }

    pub fn contains_edge(&self, edge_id: EdgeId) -> bool {
        self.edges.contains_key(&edge_id)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }

    pub fn edges(&self) -> impl Iterator<Item = &Edge> {
        self.edges.values()
    }

    pub fn node_ids(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.nodes.keys().copied()
    }

    pub fn edge_ids(&self) -> impl Iterator<Item = EdgeId> + '_ {
        self.edges.keys().copied()
    }

    pub fn outgoing(&self, node_id: NodeId) -> Vec<&Edge> {
        self.outgoing
            .get(&node_id)
            .into_iter()
            .flat_map(|ids| ids.iter())
            .filter_map(|edge_id| self.edges.get(edge_id))
            .collect()
    }

    pub fn incoming(&self, node_id: NodeId) -> Vec<&Edge> {
        self.incoming
            .get(&node_id)
            .into_iter()
            .flat_map(|ids| ids.iter())
            .filter_map(|edge_id| self.edges.get(edge_id))
            .collect()
    }

    pub fn degree(&self, node_id: NodeId) -> usize {
        self.outgoing.get(&node_id).map_or(0, BTreeSet::len)
            + self.incoming.get(&node_id).map_or(0, BTreeSet::len)
    }

    pub fn pretty_print(&self) -> String {
        let mut lines = vec![format!(
            "Graph: {} nodes, {} edges",
            self.node_count(),
            self.edge_count()
        )];

        for node in self.nodes.values() {
            if node.label.is_empty() {
                lines.push(format!("  [{}] {}", node.id, node.kind));
            } else {
                lines.push(format!("  [{}] {} \"{}\"", node.id, node.kind, node.label));
            }
        }

        for edge in self.edges.values() {
            lines.push(format!(
                "  {} ──{}──▶ {}",
                edge.source, edge.relationship, edge.target
            ));
        }

        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::{Attributes, Graph, GraphData, GraphError, Node};

    #[test]
    fn add_node_and_edge_tracks_counts_and_adjacency() {
        let mut graph = Graph::new();
        let a = graph.add_node("symbol", "x", Attributes::new());
        let b = graph.add_node("symbol", "y", Attributes::new());
        let edge_id = graph.add_edge(a, b, "relates_to").unwrap();

        assert_eq!(graph.node_count(), 2);
        assert_eq!(graph.edge_count(), 1);
        assert_eq!(graph.degree(a), 1);
        assert_eq!(graph.degree(b), 1);
        assert_eq!(graph.outgoing(a).len(), 1);
        assert_eq!(graph.incoming(b).len(), 1);
        assert!(graph.contains_edge(edge_id));
    }

    #[test]
    fn add_edge_requires_existing_nodes() {
        let mut graph = Graph::new();
        let a = graph.add_node("symbol", "x", Attributes::new());

        let err = graph.add_edge(a, 999, "relates_to").unwrap_err();
        assert_eq!(err, GraphError::MissingNode(999));
    }

    #[test]
    fn remove_node_removes_incident_edges() {
        let mut graph = Graph::new();
        let a = graph.add_node("symbol", "x", Attributes::new());
        let b = graph.add_node("symbol", "y", Attributes::new());
        let c = graph.add_node("symbol", "z", Attributes::new());
        graph.add_edge(a, b, "relates_to").unwrap();
        graph.add_edge(c, b, "depends_on").unwrap();

        assert!(graph.remove_node(b));
        assert_eq!(graph.node_count(), 2);
        assert_eq!(graph.edge_count(), 0);
        assert_eq!(graph.degree(a), 0);
        assert_eq!(graph.degree(c), 0);
    }

    #[test]
    fn graph_data_roundtrip_preserves_ids_and_shape() {
        let mut graph = Graph::new();
        let mut attrs = Attributes::new();
        attrs.insert("value".into(), "42".into());
        let a = graph.add_node("number", "lhs", attrs);
        let b = graph.add_node("number", "rhs", Attributes::new());
        graph.add_edge(a, b, "equals").unwrap();

        let data = graph.to_data();
        let restored = Graph::from_data(data.clone()).unwrap();

        assert_eq!(restored.to_data(), data);
        assert_eq!(restored.node_ids().collect::<Vec<_>>(), vec![a, b]);
    }

    #[test]
    fn from_data_rejects_edges_that_reference_missing_nodes() {
        let data = GraphData {
            nodes: vec![Node {
                id: 1,
                kind: "symbol".into(),
                label: "x".into(),
                attributes: Attributes::new(),
                uncertainty: 0.0,
            }],
            edges: vec![super::Edge {
                id: 1,
                source: 1,
                target: 2,
                relationship: "relates_to".into(),
            }],
        };

        let err = Graph::from_data(data).unwrap_err();
        assert_eq!(err, GraphError::MissingNode(2));
    }
}
