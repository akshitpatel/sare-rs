//! Minimal recursive-descent parser turning algebraic and propositional
//! expressions into a [`Graph`]. Not a full language — just enough to drive
//! the solver through HTTP/CLI without hand-building graphs.
//!
//! Grammar (operator precedence, lowest to highest):
//!     expr   := implies
//!     implies:= or   ('->' or)*
//!     or     := and  ('||' | 'or' | '|' | '∨' and)*
//!     and    := not  ('&&' | 'and' | '&' | '∧' not)*
//!     not    := ('!' | '~' | 'not' | '¬')* rel
//!     rel    := add  ('=' | '==' add)?
//!     add    := mul  ('+' | '-' mul)*
//!     mul    := unary ('*' | '/' unary)*
//!     unary  := ('-' unary) | power
//!     power  := atom ('^' power)?
//!     atom   := number | ident | '(' expr ')' | 'true' | 'false'
//!
//! Numbers and boolean constants become `constant` nodes. Identifiers (single
//! or multi-char alpha runs) become `variable` nodes. Operators become
//! `operator` nodes with canonical labels: `+ - * / ^ = not and or impl`.

use crate::graph::{Attributes, Graph, NodeId};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ParseError {
    #[error("unexpected character {0:?} at position {1}")]
    UnexpectedChar(char, usize),
    #[error("unexpected end of input")]
    UnexpectedEof,
    #[error("expected {0}")]
    Expected(&'static str),
    #[error("empty input")]
    Empty,
}

pub fn parse(input: &str) -> Result<Graph, ParseError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(ParseError::Empty);
    }
    let mut p = Parser::new(trimmed);
    let root = p.parse_expr()?;
    p.skip_ws();
    if p.pos < p.src.len() {
        return Err(ParseError::UnexpectedChar(
            p.src.as_bytes()[p.pos] as char,
            p.pos,
        ));
    }
    Ok(p.take_graph(root))
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    graph: Graph,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            graph: Graph::new(),
        }
    }

    fn take_graph(self, _root: NodeId) -> Graph {
        self.graph
    }

    // ── Character helpers ────────────────────────────────────────────────

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn advance(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.advance();
            } else {
                break;
            }
        }
    }

    fn consume_str(&mut self, lit: &str) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn consume_word(&mut self, word: &str) -> bool {
        self.skip_ws();
        let bytes = self.src.as_bytes();
        if !self.src[self.pos..].starts_with(word) {
            return false;
        }
        // Must be followed by a non-alphanumeric boundary.
        let after = self.pos + word.len();
        if after < bytes.len() && (bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_') {
            return false;
        }
        self.pos = after;
        true
    }

    // ── Grammar ──────────────────────────────────────────────────────────

    fn parse_expr(&mut self) -> Result<NodeId, ParseError> {
        self.parse_implies()
    }

    fn parse_implies(&mut self) -> Result<NodeId, ParseError> {
        let mut left = self.parse_or()?;
        loop {
            self.skip_ws();
            if self.consume_str("->") || self.consume_str("→") {
                let right = self.parse_or()?;
                left = self.binary_op("impl", left, right);
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_or(&mut self) -> Result<NodeId, ParseError> {
        let mut left = self.parse_and()?;
        loop {
            self.skip_ws();
            if self.consume_str("||")
                || self.consume_word("or")
                || self.consume_str("∨")
                || (self.peek() == Some('|')
                    && self.src.as_bytes().get(self.pos + 1) != Some(&b'|'))
            {
                if self.peek() == Some('|') {
                    self.advance();
                }
                let right = self.parse_and()?;
                left = self.binary_op("or", left, right);
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<NodeId, ParseError> {
        let mut left = self.parse_not()?;
        loop {
            self.skip_ws();
            if self.consume_str("&&")
                || self.consume_word("and")
                || self.consume_str("∧")
                || (self.peek() == Some('&')
                    && self.src.as_bytes().get(self.pos + 1) != Some(&b'&'))
            {
                if self.peek() == Some('&') {
                    self.advance();
                }
                let right = self.parse_not()?;
                left = self.binary_op("and", left, right);
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<NodeId, ParseError> {
        self.skip_ws();
        if self.consume_str("~") || self.consume_str("¬") || self.consume_word("not") {
            let operand = self.parse_not()?;
            let not_node = self.graph.add_node("operator", "not", Attributes::new());
            self.graph.add_edge(not_node, operand, "operand").unwrap();
            Ok(not_node)
        } else if self.peek() == Some('!') && self.src.as_bytes().get(self.pos + 1) != Some(&b'=') {
            self.advance();
            let operand = self.parse_not()?;
            let not_node = self.graph.add_node("operator", "not", Attributes::new());
            self.graph.add_edge(not_node, operand, "operand").unwrap();
            Ok(not_node)
        } else {
            self.parse_rel()
        }
    }

    fn parse_rel(&mut self) -> Result<NodeId, ParseError> {
        let left = self.parse_add()?;
        self.skip_ws();
        if self.consume_str("==") || self.consume_str("=") {
            let right = self.parse_add()?;
            Ok(self.binary_op("=", left, right))
        } else {
            Ok(left)
        }
    }

    fn parse_add(&mut self) -> Result<NodeId, ParseError> {
        let mut left = self.parse_mul()?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some('+') => "+",
                Some('-') => "-",
                _ => break,
            };
            self.advance();
            let right = self.parse_mul()?;
            left = self.binary_op(op, left, right);
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<NodeId, ParseError> {
        let mut left = self.parse_unary()?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some('*') => "*",
                Some('/') => "/",
                _ => break,
            };
            self.advance();
            let right = self.parse_unary()?;
            left = self.binary_op(op, left, right);
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<NodeId, ParseError> {
        self.skip_ws();
        if self.peek() == Some('-') {
            self.advance();
            let inner = self.parse_unary()?;
            let neg = self.graph.add_node("operator", "neg", Attributes::new());
            self.graph.add_edge(neg, inner, "operand").unwrap();
            Ok(neg)
        } else {
            self.parse_power()
        }
    }

    fn parse_power(&mut self) -> Result<NodeId, ParseError> {
        let base = self.parse_atom()?;
        self.skip_ws();
        if self.consume_str("^") {
            let exp = self.parse_power()?; // right-assoc
            Ok(self.binary_op("^", base, exp))
        } else {
            Ok(base)
        }
    }

    fn parse_atom(&mut self) -> Result<NodeId, ParseError> {
        self.skip_ws();
        match self.peek() {
            None => Err(ParseError::UnexpectedEof),
            Some('(') => {
                self.advance();
                let inner = self.parse_expr()?;
                self.skip_ws();
                if !self.consume_str(")") {
                    return Err(ParseError::Expected(")"));
                }
                Ok(inner)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.parse_number(),
            Some(c) if c.is_ascii_alphabetic() || c == '_' => self.parse_ident_or_keyword(),
            Some(c) => Err(ParseError::UnexpectedChar(c, self.pos)),
        }
    }

    fn parse_number(&mut self) -> Result<NodeId, ParseError> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == '.' {
                self.advance();
            } else {
                break;
            }
        }
        let label = self.src[start..self.pos].to_string();
        Ok(self.graph.add_node("constant", label, Attributes::new()))
    }

    fn parse_ident_or_keyword(&mut self) -> Result<NodeId, ParseError> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == '_' {
                self.advance();
            } else {
                break;
            }
        }
        let name = &self.src[start..self.pos];
        let node = match name {
            "true" | "True" | "TRUE" => self.graph.add_node("constant", "true", Attributes::new()),
            "false" | "False" | "FALSE" => {
                self.graph.add_node("constant", "false", Attributes::new())
            }
            other => self.graph.add_node("variable", other, Attributes::new()),
        };
        Ok(node)
    }

    fn binary_op(&mut self, op: &str, left: NodeId, right: NodeId) -> NodeId {
        let node = self.graph.add_node("operator", op, Attributes::new());
        self.graph.add_edge(node, left, "lhs").unwrap();
        self.graph.add_edge(node, right, "rhs").unwrap();
        node
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simple_arithmetic() {
        let g = parse("x + 0").unwrap();
        // expect: + with children x (variable) and 0 (constant) — 3 nodes
        assert_eq!(g.node_count(), 3);
        let labels: Vec<_> = g
            .nodes()
            .map(|n| (n.kind.clone(), n.label.clone()))
            .collect();
        assert!(labels.contains(&("operator".into(), "+".into())));
        assert!(labels.contains(&("variable".into(), "x".into())));
        assert!(labels.contains(&("constant".into(), "0".into())));
    }

    #[test]
    fn parses_double_negation() {
        let g = parse("~(~A)").unwrap();
        // outer not, inner not, A — 3 nodes
        assert_eq!(g.node_count(), 3);
        assert_eq!(g.nodes().filter(|n| n.label == "not").count(), 2);
    }

    #[test]
    fn parses_and_or_precedence() {
        // `A and B or C` → (A and B) or C
        let g = parse("A and B or C").unwrap();
        // nodes: A B C and or — 5 nodes
        assert_eq!(g.node_count(), 5);
    }

    #[test]
    fn parses_true_false_as_constants() {
        let g = parse("A and true").unwrap();
        let truth = g
            .nodes()
            .find(|n| n.label == "true")
            .expect("true constant");
        assert_eq!(truth.kind, "constant");
    }

    #[test]
    fn parses_parentheses_and_mul_over_add() {
        let g = parse("(a + b) * c").unwrap();
        // a b + c * — 5 nodes
        assert_eq!(g.node_count(), 5);
    }

    #[test]
    fn empty_is_error() {
        assert!(matches!(parse(""), Err(ParseError::Empty)));
    }

    #[test]
    fn trailing_garbage_is_error() {
        assert!(parse("x + 0 @@@").is_err());
    }

    #[test]
    fn parser_feeds_search_end_to_end() {
        use crate::energy::EnergyEvaluator;
        use crate::search::{BeamSearch, SearchConfig};
        use crate::transforms::default_registry;

        let g = parse("x + 0").unwrap();
        let summary = BeamSearch.search(
            &g,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig::default(),
        );
        assert!(summary.solved);
        assert_eq!(summary.final_graph.node_count(), 1);
    }

    #[test]
    fn parser_handles_double_not_end_to_end() {
        use crate::energy::EnergyEvaluator;
        use crate::search::{BeamSearch, SearchConfig};
        use crate::transforms::default_registry;

        let g = parse("not not A").unwrap();
        let summary = BeamSearch.search(
            &g,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig::default(),
        );
        assert!(summary.solved);
        assert_eq!(summary.final_graph.node_count(), 1);
        assert_eq!(summary.final_graph.nodes().next().unwrap().label, "A");
    }
}
