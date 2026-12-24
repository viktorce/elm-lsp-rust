//! A walk over a syntax tree that asks for little: one cursor for the whole
//! tree, and the kinds of nodes as numbers.
//!
//! `Node::kind` reads the kind's name out of the grammar and checks that it is
//! UTF-8, and `Node::walk` allocates a cursor. Both are cheap once. The index
//! is built from every node of every file, where they took more time than
//! everything done with the nodes.

use std::sync::LazyLock;
use tree_sitter::Node;

macro_rules! node_kinds {
    ($($kind:ident = $name:literal),* $(,)?) => {
        /// The kinds of nodes that the index tells apart
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum NodeKind {
            $($kind,)*
            /// Any other kind, a syntax error among them
            Other,
        }

        impl NodeKind {
            fn named(name: &str) -> Self {
                match name {
                    $($name => NodeKind::$kind,)*
                    _ => NodeKind::Other,
                }
            }
        }
    };
}

node_kinds! {
    AsClause = "as_clause",
    CaseOfBranch = "case_of_branch",
    Dot = "dot",
    ExposedType = "exposed_type",
    ExposedValue = "exposed_value",
    ExposingList = "exposing_list",
    Field = "field",
    FieldAccessExpr = "field_access_expr",
    FieldType = "field_type",
    File = "file",
    FunctionCallExpr = "function_call_expr",
    FunctionDeclarationLeft = "function_declaration_left",
    ImportClause = "import_clause",
    LowerCaseIdentifier = "lower_case_identifier",
    ModuleDeclaration = "module_declaration",
    Pattern = "pattern",
    PortAnnotation = "port_annotation",
    RecordBaseIdentifier = "record_base_identifier",
    TypeAliasDeclaration = "type_alias_declaration",
    TypeDeclaration = "type_declaration",
    TypeExpression = "type_expression",
    TypeRef = "type_ref",
    UnionPattern = "union_pattern",
    UpperCaseIdentifier = "upper_case_identifier",
    UpperCaseQid = "upper_case_qid",
    ValueDeclaration = "value_declaration",
    ValueExpr = "value_expr",
    ValueQid = "value_qid",
}

/// The kind of each number that the grammar gives to one
static KINDS: LazyLock<Vec<NodeKind>> = LazyLock::new(|| {
    let language = crate::parser::elm_language();
    (0..language.node_kind_count())
        .map(|id| {
            language
                .node_kind_for_id(id as u16)
                .map_or(NodeKind::Other, NodeKind::named)
        })
        .collect()
});

impl NodeKind {
    pub fn of(node: Node) -> Self {
        // The number of a syntax error lies beyond those of the grammar
        KINDS
            .get(usize::from(node.kind_id()))
            .copied()
            .unwrap_or(NodeKind::Other)
    }
}

/// A node where a walk comes by it
#[derive(Clone, Copy)]
pub struct Place<'t> {
    pub node: Node<'t>,
    pub kind: NodeKind,
    /// The kind of the sibling in front of it. `Node::prev_sibling` looks for
    /// that one from the root down.
    pub previous: Option<NodeKind>,
}

/// Call `enter` for `root` and each node below it, a node before its
/// children, with the nodes above it, the root first. The children of a node
/// are passed over where `enter` returns false.
pub fn visit<'t>(root: Node<'t>, mut enter: impl FnMut(&[Place<'t>], Place<'t>) -> bool) {
    let mut cursor = root.walk();
    let mut above: Vec<Place<'t>> = Vec::new();
    let mut previous = None;
    loop {
        let node = cursor.node();
        let place = Place {
            node,
            kind: NodeKind::of(node),
            previous,
        };
        if enter(&above, place) && cursor.goto_first_child() {
            above.push(place);
            previous = None;
            continue;
        }
        let mut left = place.kind;
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                return;
            }
            match above.pop() {
                Some(parent) => left = parent.kind,
                None => return,
            }
        }
        previous = Some(left);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "module Main exposing (..)\n\nimport Dict as D\n\n\ntype Msg\n    = Go { to : Int }\n\n\n-- a comment\nrun model =\n    let\n        next =\n            model.count + D.size model.all\n    in\n    { model | count = next }\n\n\nbroken = (\n";

    /// The walk as `Node` offers it, to compare with
    fn by_nodes<'t>(node: Node<'t>, depth: usize, found: &mut Vec<(usize, Node<'t>)>) {
        found.push((depth, node));
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            by_nodes(child, depth + 1, found);
        }
    }

    #[test]
    fn test_a_walk_comes_by_each_node_in_order_and_knows_what_is_around_it() {
        let tree = crate::parser::parse_elm(SOURCE).unwrap();
        let mut expected = Vec::new();
        by_nodes(tree.root_node(), 0, &mut expected);

        let mut found = Vec::new();
        visit(tree.root_node(), |above, place| {
            assert_eq!(above.last().map(|p| p.node), place.node.parent());
            assert_eq!(
                place.previous,
                place.node.prev_sibling().map(NodeKind::of),
                "{:?}",
                place.node
            );
            assert_eq!(place.kind, NodeKind::named(place.node.kind()));
            found.push((above.len(), place.node));
            true
        });
        assert!(found.len() > 50);
        assert_eq!(found, expected);
    }

    #[test]
    fn test_a_walk_passes_over_the_children_that_are_not_asked_for() {
        let tree = crate::parser::parse_elm(SOURCE).unwrap();
        let mut found = Vec::new();
        visit(tree.root_node(), |_, place| {
            found.push(place.kind);
            place.kind == NodeKind::File
        });
        let root = tree.root_node();
        assert_eq!(found.len(), 1 + root.child_count());
    }
}
