//! The uses of names in the files of the project, by the names.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use tower_lsp::lsp_types::{Position, Range, Url};
use tree_sitter::Node;

use super::{ExposingInfo, ImportInfo, SymbolReference};
use crate::binder::BoundSymbolKind;
use crate::syntax::{NodeKind, Place};

/// Where a file writes a name. A name lies on one line. A large project has
/// millions of these, so each holds what sets it apart alone.
#[derive(Clone, Copy, Debug)]
struct Written {
    line: u32,
    start: u32,
    end: u32,
    kind: BoundSymbolKind,
}

/// The uses of one name in one file, as far as they mean the same
#[derive(Debug)]
pub(super) struct Uses {
    uri: Arc<Url>,
    /// The module that the file takes the name from, where the use or an
    /// import tells it
    pub(super) module: Option<Arc<str>>,
    places: Box<[Written]>,
}

impl Uses {
    pub(super) fn uri(&self) -> &Url {
        &self.uri
    }

    pub(super) fn references(&self) -> impl Iterator<Item = SymbolReference> + '_ {
        self.places.iter().map(|place| SymbolReference {
            uri: Arc::clone(&self.uri),
            range: Range {
                start: Position::new(place.line, place.start),
                end: Position::new(place.line, place.end),
            },
            is_definition: false,
            kind: Some(place.kind),
            type_context: None,
        })
    }
}

/// The uses of names in one file, each name without its module
pub(super) type FileUses = Vec<(Arc<str>, Uses)>;

/// The uses of every name, by the name without its module. The uses of
/// `greet`, `Utils.greet` and `Other.greet` lie together, so that a search
/// for one of them looks at no other name.
#[derive(Default)]
pub(super) struct References {
    by_name: HashMap<Arc<str>, Vec<Uses>>,
    /// The names that each file uses, to find its uses again
    by_file: HashMap<Arc<Url>, HashSet<Arc<str>>>,
}

impl References {
    /// The uses of `name`, given without its module
    pub(super) fn of(&self, name: &str) -> &[Uses] {
        self.by_name.get(name).map_or(&[], Vec::as_slice)
    }

    pub(super) fn add(&mut self, uri: &Arc<Url>, uses: FileUses) {
        let names = self.by_file.entry(Arc::clone(uri)).or_default();
        for (name, uses) in uses {
            // One text for each name, whichever file it came from first
            let name = match self.by_name.get_key_value(&name) {
                Some((known, _)) => Arc::clone(known),
                None => name,
            };
            names.insert(Arc::clone(&name));
            self.by_name.entry(name).or_default().push(uses);
        }
    }

    /// Take out the uses of a file, given with the very URI that they were
    /// added with. A common name is used in most files, so no text is compared.
    pub(super) fn remove(&mut self, uri: &Arc<Url>) {
        for name in self.by_file.remove(uri).into_iter().flatten() {
            if let Some(uses) = self.by_name.get_mut(&name) {
                uses.retain(|uses| !Arc::ptr_eq(&uses.uri, uri));
                if uses.is_empty() {
                    self.by_name.remove(&name);
                }
            }
        }
    }
}

/// Gathers the uses of names in one file, from a walk over its tree
pub(super) struct Collector<'s> {
    source: &'s str,
    imports: &'s [ImportInfo],
    /// Each name as the file writes it, with its places
    written: HashMap<&'s str, Vec<Written>>,
}

impl<'s> Collector<'s> {
    pub(super) fn new(source: &'s str, imports: &'s [ImportInfo]) -> Self {
        Self {
            source,
            imports,
            written: HashMap::new(),
        }
    }

    /// Take in the use that `place` is, if it is one. False for a node whose
    /// children hold no uses of their own.
    pub(super) fn enter(&mut self, above: &[Place], place: Place) -> bool {
        let node = place.node;
        match place.kind {
            // A name and the module that it is written after, if any: its
            // parts are no uses of their own, and `Alias.map` is no use of a
            // `map` that an import exposes
            NodeKind::ValueQid | NodeKind::UpperCaseQid => {
                if !is_module_name_in_import(above) {
                    self.record(node, above, place);
                }
                false
            }
            NodeKind::LowerCaseIdentifier | NodeKind::UpperCaseIdentifier => {
                if !is_in_declaration_context(above) {
                    self.record(node, above, place);
                }
                true
            }
            _ => true,
        }
    }

    fn record(&mut self, node: Node, above: &[Place], place: Place) {
        let text = &self.source[node.byte_range()];
        let end = node.end_position();
        // A qualified name refers to its last part
        let name = text.rsplit_once('.').map_or(text, |(_, name)| name);
        self.written.entry(text).or_default().push(Written {
            line: end.row as u32,
            start: (end.column - name.len()) as u32,
            end: end.column as u32,
            kind: kind_of_use(name, above, place),
        });
    }

    pub(super) fn finish(self, uri: &Arc<Url>) -> FileUses {
        let Self {
            imports, written, ..
        } = self;
        // The modules are those of the imports for the most part
        let mut modules: HashSet<Arc<str>> = HashSet::new();
        written
            .into_iter()
            .map(|(text, places)| {
                let (module, name) = resolved(text, imports);
                let module = module.map(|module| match modules.get(module.as_str()) {
                    Some(known) => Arc::clone(known),
                    None => {
                        let module: Arc<str> = Arc::from(module);
                        modules.insert(Arc::clone(&module));
                        module
                    }
                });
                let uses = Uses {
                    uri: Arc::clone(uri),
                    module,
                    places: places.into_boxed_slice(),
                };
                (Arc::from(name), uses)
            })
            .collect()
    }
}

/// The module that `text`, a name as a file with `imports` writes it, comes
/// from, where the text or an import tells it, and the name without it
fn resolved<'s>(text: &'s str, imports: &[ImportInfo]) -> (Option<String>, &'s str) {
    if let Some((qualifier, name)) = text.rsplit_once('.') {
        // An alias has no dot, so it can only be the first part
        let (first, rest) = match qualifier.split_once('.') {
            Some((first, rest)) => (first, Some(rest)),
            None => (qualifier, None),
        };
        let module = imports
            .iter()
            .find(|import| import.alias.as_deref() == Some(first))
            .map(|import| match rest {
                Some(rest) => format!("{}.{}", import.module_name, rest),
                None => import.module_name.clone(),
            });
        return (Some(module.unwrap_or_else(|| qualifier.to_string())), name);
    }

    // `Type(..)` exposes the type of that name. Its variants, which only the
    // declaration of the type tells, stay without a module, and so does
    // what `exposing (..)` may bring.
    let exposing = imports.iter().find(|import| match &import.exposing {
        ExposingInfo::All => false,
        ExposingInfo::Explicit(_) => import.exposing.exposes_type(text),
    });
    (exposing.map(|import| import.module_name.clone()), text)
}

/// The kind of symbol that the name `name` at `place` refers to, read from
/// the nearest of the nodes above it
fn kind_of_use(name: &str, above: &[Place], place: Place) -> BoundSymbolKind {
    // The name's own case: `Other.helper` is a function, though its module is capitalized
    let is_uppercase = name.chars().next().is_some_and(char::is_uppercase);
    let by_case = |upper, lower| if is_uppercase { upper } else { lower };

    let mut current = place;
    for parent in above.iter().rev() {
        match parent.kind {
            NodeKind::TypeRef | NodeKind::TypeExpression => {
                return by_case(BoundSymbolKind::Type, BoundSymbolKind::TypeVariable);
            }
            NodeKind::ValueExpr | NodeKind::FunctionCallExpr => {
                return by_case(BoundSymbolKind::UnionConstructor, BoundSymbolKind::Function);
            }
            NodeKind::Pattern | NodeKind::UnionPattern | NodeKind::CaseOfBranch => {
                return by_case(
                    BoundSymbolKind::UnionConstructor,
                    BoundSymbolKind::CasePattern,
                );
            }
            NodeKind::FieldAccessExpr => {
                let is_field = current.kind == NodeKind::LowerCaseIdentifier
                    && current.previous == Some(NodeKind::Dot);
                return if is_field {
                    BoundSymbolKind::FieldType
                } else {
                    BoundSymbolKind::Function
                };
            }
            NodeKind::RecordBaseIdentifier => return BoundSymbolKind::Function,
            NodeKind::FieldType => return BoundSymbolKind::FieldType,
            // The name of the field, and not a name in its value
            NodeKind::Field if current.node == place.node => return BoundSymbolKind::FieldType,
            NodeKind::PortAnnotation => return BoundSymbolKind::Port,
            NodeKind::ExposedType => return BoundSymbolKind::Type,
            NodeKind::ExposedValue => return BoundSymbolKind::Function,
            NodeKind::File => break,
            _ => {}
        }
        current = *parent;
    }
    by_case(BoundSymbolKind::UnionConstructor, BoundSymbolKind::Function)
}

/// A module name directly under an import, its `as` clause or the module
/// line, as opposed to a name in their exposing lists
fn is_module_name_in_import(above: &[Place]) -> bool {
    above.last().is_some_and(|parent| {
        matches!(
            parent.kind,
            NodeKind::ImportClause | NodeKind::AsClause | NodeKind::ModuleDeclaration
        )
    })
}

/// True when the identifier with the nodes `above` it declares a name or is
/// part of a module name, rather than referring to a symbol
fn is_in_declaration_context(above: &[Place]) -> bool {
    for (depth, parent) in above.iter().enumerate().rev() {
        match parent.kind {
            NodeKind::FunctionDeclarationLeft
            | NodeKind::TypeDeclaration
            | NodeKind::TypeAliasDeclaration
            | NodeKind::PortAnnotation => return true,
            // In a module line or an import, the module's name is no
            // reference, and an item of its exposing list is one
            NodeKind::ModuleDeclaration | NodeKind::ImportClause => {
                return !above[depth + 1..].iter().any(|p| {
                    matches!(
                        p.kind,
                        NodeKind::ExposingList | NodeKind::ExposedType | NodeKind::ExposedValue
                    )
                });
            }
            _ => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn import(module: &str, alias: Option<&str>, exposing: &[&str]) -> ImportInfo {
        ImportInfo {
            module_name: module.to_string(),
            alias: alias.map(str::to_string),
            exposing: ExposingInfo::Explicit(exposing.iter().map(|s| s.to_string()).collect()),
        }
    }

    #[test]
    fn test_a_name_is_resolved_by_the_alias_or_the_list_that_brings_it() {
        let imports = [
            import("Json.Decode", Some("D"), &["Decoder"]),
            import("Page.Home", None, &["Msg(..)", "view"]),
        ];
        let resolved = |text| {
            let (module, name) = resolved(text, &imports);
            (module.unwrap_or_default(), name)
        };
        assert_eq!(resolved("D.map"), ("Json.Decode".to_string(), "map"));
        assert_eq!(
            resolved("D.Extra.map"),
            ("Json.Decode.Extra".to_string(), "map")
        );
        assert_eq!(resolved("Page.Home.map"), ("Page.Home".to_string(), "map"));
        assert_eq!(resolved("Decoder"), ("Json.Decode".to_string(), "Decoder"));
        assert_eq!(resolved("Msg"), ("Page.Home".to_string(), "Msg"));
        assert_eq!(resolved("view"), ("Page.Home".to_string(), "view"));
        assert_eq!(resolved("other"), (String::new(), "other"));
    }

    #[test]
    fn test_the_uses_of_a_file_go_and_those_of_the_others_stay() {
        let uri = |name: &str| Arc::new(Url::parse(&format!("file:///{name}.elm")).unwrap());
        let uses = |uri: &Arc<Url>, names: &[&str]| -> FileUses {
            names
                .iter()
                .map(|name| {
                    let uses = Uses {
                        uri: Arc::clone(uri),
                        module: None,
                        places: Box::new([]),
                    };
                    (Arc::from(*name), uses)
                })
                .collect()
        };
        let (a, b) = (uri("A"), uri("B"));
        let mut references = References::default();
        references.add(&a, uses(&a, &["one", "both"]));
        references.add(&b, uses(&b, &["both", "two"]));

        references.remove(&a);
        assert!(references.of("one").is_empty());
        assert_eq!(references.of("both").len(), 1);
        assert_eq!(references.of("both")[0].uri(), &*b);
        assert!(!references.by_name.contains_key("one"));

        references.remove(&b);
        assert!(references.by_name.is_empty() && references.by_file.is_empty());
    }
}
