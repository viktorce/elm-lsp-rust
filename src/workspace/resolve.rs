//! Name resolution for the renames.
//!
//! A name in Elm source is resolved the way the compiler resolves it: a
//! qualified name through the import whose module name or alias is its
//! qualifier, an unqualified one through the local bindings around it, then
//! the declarations of its own module, then the imports that expose it.
//! Values, types and constructors are three namespaces, so `Lookup` the type
//! and `Lookup` the variant are different names. Matching a use by its text
//! alone would catch every namesake, which is why the renames go through here.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use tower_lsp::lsp_types::*;

use super::{ElmModule, ExposingInfo, ImportInfo, Workspace};
use crate::elm_scan::{contains_whole_word, keep_declarations};
use crate::field_inference::{bound_names, collect_pattern_names, text};
use crate::parallel::in_parallel;
use crate::parser::{child_of_kind, is_closed_record_alias, range_of};

/// The kind of thing a name names. Each kind has names of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Namespace {
    /// Functions, constants and ports
    Value,
    /// Custom types and type aliases
    Type,
    /// Variants, and the constructor of a record type alias
    Constructor,
}

/// The variants of the custom types of the core library that every module
/// can name, each with the module that declares it
pub(super) const CORE_VARIANTS: [(&str, &[&str]); 4] = [
    ("Basics", &["True", "False"]),
    ("Maybe", &["Just", "Nothing"]),
    ("Result", &["Ok", "Err"]),
    ("Basics", &["LT", "EQ", "GT"]),
];

/// All the variants of the core library's type that has this variant, in the
/// module where the name says which one declares it
fn core_variants(module: Option<&str>, variant: &str) -> Option<Vec<String>> {
    CORE_VARIANTS
        .iter()
        .find(|(home, variants)| {
            module.is_none_or(|module| module == *home) && variants.contains(&variant)
        })
        .map(|(_, variants)| variants.iter().map(|v| v.to_string()).collect())
}

/// A top-level declaration of a module, which a rename starts from.
#[derive(Debug, Clone, Copy)]
pub struct Target<'a> {
    pub module: &'a str,
    pub name: &'a str,
    pub namespace: Namespace,
}

/// The top-level names a module declares.
#[derive(Debug, Default)]
pub(super) struct Declared {
    values: HashSet<String>,
    types: HashSet<String>,
    constructors: HashSet<String>,
    /// The constructors each type brings along: the variants of a custom
    /// type, and the alias itself for a record type alias
    constructors_of: HashMap<String, Vec<String>>,
    /// The record type aliases. Listed in an exposing list without `(..)`,
    /// one lets its constructor out, and a custom type does not.
    record_aliases: HashSet<String>,
}

impl Declared {
    /// Build `Declared` directly from the indexed top-level symbols of an `ElmModule`,
    /// without parsing a tree-sitter AST.
    pub(super) fn from_module(module: &ElmModule) -> Self {
        let mut declared = Declared::default();
        for sym in &module.symbols {
            match sym.kind {
                SymbolKind::FUNCTION => {
                    if sym.is_top_level {
                        declared.values.insert(sym.name.clone());
                    }
                }
                SymbolKind::INTERFACE => {
                    declared.values.insert(sym.name.clone());
                }
                SymbolKind::ENUM => {
                    let variants: Vec<String> =
                        sym.variants.iter().map(|v| v.name.clone()).collect();
                    declared.constructors.extend(variants.iter().cloned());
                    declared.constructors_of.insert(sym.name.clone(), variants);
                    declared.types.insert(sym.name.clone());
                }
                SymbolKind::STRUCT => {
                    if sym.is_record_alias {
                        declared.record_aliases.insert(sym.name.clone());
                        declared.constructors.insert(sym.name.clone());
                        declared
                            .constructors_of
                            .insert(sym.name.clone(), vec![sym.name.clone()]);
                    }
                    declared.types.insert(sym.name.clone());
                }
                _ => {}
            }
        }
        declared
    }

    pub(super) fn of(root: tree_sitter::Node, source: &str) -> Self {
        let mut declared = Declared::default();
        let mut cursor = root.walk();
        for node in root.children(&mut cursor) {
            match node.kind() {
                "value_declaration" => {
                    let name = node
                        .child_by_field_name("functionDeclarationLeft")
                        .and_then(|left| left.child(0));
                    if let Some(name) = name {
                        declared.values.insert(text(name, source).to_string());
                    }
                }
                "port_annotation" => {
                    if let Some(name) = node.child_by_field_name("name") {
                        declared.values.insert(text(name, source).to_string());
                    }
                }
                "type_declaration" => {
                    let Some(name) = node.child_by_field_name("name") else {
                        continue;
                    };
                    let name = text(name, source).to_string();
                    let variants = variant_names(node, source);
                    declared.constructors.extend(variants.iter().cloned());
                    declared.constructors_of.insert(name.clone(), variants);
                    declared.types.insert(name);
                }
                "type_alias_declaration" => {
                    let Some(name) = node.child_by_field_name("name") else {
                        continue;
                    };
                    let name = text(name, source).to_string();
                    if is_closed_record_alias(node) {
                        declared.record_aliases.insert(name.clone());
                        declared.constructors.insert(name.clone());
                        declared
                            .constructors_of
                            .insert(name.clone(), vec![name.clone()]);
                    }
                    declared.types.insert(name);
                }
                _ => {}
            }
        }
        declared
    }

    /// All the variants of the custom type that has this variant
    fn variants_alongside(&self, variant: &str) -> Option<&Vec<String>> {
        self.constructors_of
            .iter()
            .find(|(type_name, constructors)| {
                !self.record_aliases.contains(*type_name)
                    && constructors
                        .iter()
                        .any(|constructor| constructor == variant)
            })
            .map(|(_, constructors)| constructors)
    }

    pub(super) fn has(&self, namespace: Namespace, name: &str) -> bool {
        match namespace {
            Namespace::Value => self.values.contains(name),
            Namespace::Type => self.types.contains(name),
            Namespace::Constructor => self.constructors.contains(name),
        }
    }

    pub(super) fn is_record_alias(&self, name: &str) -> bool {
        self.record_aliases.contains(name)
    }

    pub(super) fn type_of_variant(&self, variant: &str) -> Option<&str> {
        self.constructors_of
            .iter()
            .find(|(type_name, constructors)| {
                !self.record_aliases.contains(*type_name)
                    && constructors.iter().any(|c| c == variant)
            })
            .map(|(type_name, _)| type_name.as_str())
    }
}

/// As many modules as `Spelling` keeps at most
const SPELLING_MODULES_KEPT: usize = 16;

/// What the last request by name read, for the next one that has the same names:
/// a removal follows its preview, and the rename of a record alias looks for a
/// type and for a constructor
#[derive(Default)]
pub(super) struct Spelling {
    names: Vec<String>,
    modules: HashMap<Url, Reduced>,
}

/// A module with nothing but the declarations that spell some names
#[derive(Clone)]
struct Reduced {
    /// The whole text of the module, which tells whether it has changed since
    whole: Arc<str>,
    source: Arc<str>,
    tree: Arc<tree_sitter::Tree>,
}

/// What each module declares, read from the index when it is asked for: most
/// requests look at a few of the project's modules
#[derive(Default)]
pub(super) struct Declarations<'a> {
    modules: HashMap<&'a str, (Option<&'a ElmModule>, OnceLock<Declared>)>,
}

impl<'a> Declarations<'a> {
    fn of_modules(modules: impl Iterator<Item = &'a ElmModule>) -> Self {
        let entry =
            |module: &'a ElmModule| (module.module_name.as_str(), (Some(module), OnceLock::new()));
        Self {
            modules: modules.map(entry).collect(),
        }
    }

    /// Take `own` for what the module declares, whatever the index says
    pub(super) fn insert(&mut self, module: &'a str, own: Declared) {
        self.modules.insert(module, (None, OnceLock::from(own)));
    }

    pub(super) fn get(&self, module: &str) -> Option<&Declared> {
        let (indexed, declared) = self.modules.get(module)?;
        Some(declared.get_or_init(|| indexed.map(Declared::from_module).unwrap_or_default()))
    }

    fn contains_key(&self, module: &str) -> bool {
        self.modules.contains_key(module)
    }
}

/// The names of a custom type's variants
pub(super) fn variant_names(declaration: tree_sitter::Node, source: &str) -> Vec<String> {
    let mut cursor = declaration.walk();
    declaration
        .children_by_field_name("unionVariant", &mut cursor)
        .filter_map(|variant| variant.child_by_field_name("name"))
        .map(|name| text(name, source).to_string())
        .collect()
}

/// Where a name stands, which decides how it resolves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Site<'s> {
    /// A use in an expression, a pattern or a type
    Use,
    /// The name in a top-level declaration, or in the module's exposing list
    OwnModule,
    /// An entry in the exposing list of an import of this module
    ImportOf(&'s str),
}

/// One name in a module's source.
#[derive(Debug, Clone, Copy)]
pub(super) struct Occurrence<'s> {
    pub(super) namespace: Namespace,
    pub(super) qualifier: Option<&'s str>,
    pub(super) name: &'s str,
    /// The name alone, without its qualifier
    pub(super) range: Range,
    pub(super) site: Site<'s>,
}

impl Occurrence<'_> {
    /// Whether a local binding holds the name, which only a bare value can have
    pub(super) fn is_local(&self, bound: &[&str]) -> bool {
        self.namespace == Namespace::Value && self.qualifier.is_none() && bound.contains(&self.name)
    }
}

/// A qualified or unqualified name: the qualifier, if any, and the last part.
pub(super) fn split_qid<'s>(
    qid: tree_sitter::Node<'s>,
    source: &'s str,
) -> Option<(Option<&'s str>, tree_sitter::Node<'s>)> {
    let last = qid.child(u32::try_from(qid.child_count().checked_sub(1)?).ok()?)?;
    let qualifier = (last.start_byte() > qid.start_byte())
        .then(|| source[qid.start_byte()..last.start_byte()].trim_end_matches('.'));
    Some((qualifier, last))
}

/// The parts of a module, its declarations and what stands above them, that
/// spell the name: the only ones where a walk can come across it
pub(super) fn parts_spelling<'t>(view: &'t ModuleView, name: &str) -> Vec<tree_sitter::Node<'t>> {
    let root = view.tree.root_node();
    let mut cursor = root.walk();
    root.children(&mut cursor)
        .filter(|part| contains_whole_word(text(*part, &view.source), name))
        .collect()
}

/// The first name below `node` that `wanted` accepts of those that are bound
/// locally: a parameter, a variable of a pattern, or a declaration in a `let`
pub(super) fn local_binding<'t>(
    node: tree_sitter::Node<'t>,
    source: &str,
    wanted: &dyn Fn(&str) -> bool,
) -> Option<tree_sitter::Node<'t>> {
    local_binding_below(
        node,
        node.parent().map(|parent| parent.kind()),
        source,
        wanted,
    )
}

/// `local_binding` for a node whose parent has the kind `parent`. Uses an
/// explicit stack so deeply nested syntax trees cannot overflow the call stack.
fn local_binding_below<'t>(
    root: tree_sitter::Node<'t>,
    root_parent: Option<&'static str>,
    source: &str,
    wanted: &dyn Fn(&str) -> bool,
) -> Option<tree_sitter::Node<'t>> {
    let mut stack: Vec<(tree_sitter::Node<'t>, Option<&'static str>)> = vec![(root, root_parent)];
    let mut children_buf = Vec::new();
    while let Some((node, parent)) = stack.pop() {
        let top_level = parent == Some("file");
        let bound = match node.kind() {
            "lower_pattern" => Some(node),
            "value_declaration" if !top_level => node
                .child_by_field_name("functionDeclarationLeft")
                .and_then(|left| left.child(0)),
            _ => None,
        };
        if let Some(name) = bound.filter(|name| wanted(text(*name, source))) {
            return Some(name);
        }
        let kind = node.kind();
        children_buf.clear();
        let mut cursor = node.walk();
        children_buf.extend(node.children(&mut cursor));
        for child in children_buf.drain(..).rev() {
            stack.push((child, Some(kind)));
        }
    }
    None
}

/// Visit every name of a module with the local bindings in force where it
/// stands. A local binding can only hide a value.
pub(super) fn walk<'s>(
    node: tree_sitter::Node<'s>,
    source: &'s str,
    bound: &mut Vec<&'s str>,
    visit: &mut dyn FnMut(Occurrence<'s>, &[&'s str]),
) {
    walk_below(
        node,
        node.parent().map(|parent| parent.kind()),
        source,
        bound,
        visit,
    );
}

/// `walk` for a node whose parent has the kind `parent`, using an explicit
/// stack with scope-restore frames so deeply nested expressions cannot
/// overflow the call stack.
fn walk_below<'s>(
    root: tree_sitter::Node<'s>,
    root_parent: Option<&'static str>,
    source: &'s str,
    bound: &mut Vec<&'s str>,
    visit: &mut dyn FnMut(Occurrence<'s>, &[&'s str]),
) {
    enum WalkStep<'s> {
        Visit(tree_sitter::Node<'s>, Option<&'static str>),
        Truncate(usize),
    }

    let mut emit =
        |namespace, qualifier, name_node: tree_sitter::Node<'s>, site, bound: &[&'s str]| {
            visit(
                Occurrence {
                    namespace,
                    qualifier,
                    name: text(name_node, source),
                    range: range_of(name_node),
                    site,
                },
                bound,
            )
        };

    let mut stack = vec![WalkStep::Visit(root, root_parent)];
    let mut children_buf = Vec::new();
    while let Some(step) = stack.pop() {
        let (node, parent) = match step {
            WalkStep::Truncate(depth) => {
                bound.truncate(depth);
                continue;
            }
            WalkStep::Visit(node, parent) => (node, parent),
        };
        let depth = bound.len();
        let top_level = parent == Some("file");

        match node.kind() {
            "value_expr" => {
                if let Some(qid) = node.child_by_field_name("name") {
                    let namespace = if qid.kind() == "value_qid" {
                        Namespace::Value
                    } else {
                        Namespace::Constructor
                    };
                    if let Some((qualifier, name)) = split_qid(qid, source) {
                        emit(namespace, qualifier, name, Site::Use, bound);
                    }
                }
                continue;
            }
            "record_base_identifier" => {
                // In a record type it is a type variable
                if parent == Some("record_expr") {
                    if let Some(name) = node.child(0) {
                        emit(Namespace::Value, None, name, Site::Use, bound);
                    }
                }
                continue;
            }
            "type_annotation" => {
                if let Some(name) = node.child_by_field_name("name") {
                    let site = if top_level {
                        Site::OwnModule
                    } else {
                        Site::Use
                    };
                    emit(Namespace::Value, None, name, site, bound);
                }
            }
            "type_ref" => {
                if let Some(qid) = node
                    .child(0)
                    .filter(|child| child.kind() == "upper_case_qid")
                {
                    if let Some((qualifier, name)) = split_qid(qid, source) {
                        emit(Namespace::Type, qualifier, name, Site::Use, bound);
                    }
                }
            }
            "union_pattern" | "nullary_constructor_argument_pattern" => {
                let qid = node.child_by_field_name("constructor").or_else(|| {
                    node.child(0)
                        .filter(|child| child.kind() == "upper_case_qid")
                });
                if let Some((qualifier, name)) = qid.and_then(|qid| split_qid(qid, source)) {
                    emit(Namespace::Constructor, qualifier, name, Site::Use, bound);
                }
            }
            "union_variant" => {
                if let Some(name) = node.child_by_field_name("name") {
                    emit(Namespace::Constructor, None, name, Site::OwnModule, bound);
                }
            }
            "type_declaration" | "type_alias_declaration" => {
                if let Some(name) = node.child_by_field_name("name") {
                    emit(Namespace::Type, None, name, Site::OwnModule, bound);
                    if node.kind() == "type_alias_declaration" && is_closed_record_alias(node) {
                        emit(Namespace::Constructor, None, name, Site::OwnModule, bound);
                    }
                }
            }
            "port_annotation" => {
                if let Some(name) = node.child_by_field_name("name") {
                    emit(Namespace::Value, None, name, Site::OwnModule, bound);
                }
            }
            "module_declaration" | "import_clause" => {
                let site = if node.kind() == "module_declaration" {
                    Site::OwnModule
                } else {
                    match node.child_by_field_name("moduleName") {
                        Some(module) => Site::ImportOf(text(module, source)),
                        None => continue,
                    }
                };
                if let Some(list) = node.child_by_field_name("exposing") {
                    let mut cursor = list.walk();
                    for entry in list.named_children(&mut cursor) {
                        let (namespace, kind) = match entry.kind() {
                            "exposed_value" => (Namespace::Value, "lower_case_identifier"),
                            "exposed_type" => (Namespace::Type, "upper_case_identifier"),
                            _ => continue,
                        };
                        if let Some(name) = child_of_kind(entry, kind) {
                            emit(namespace, None, name, site, bound);
                        }
                    }
                }
                continue;
            }
            "value_declaration" => {
                if let Some(left) = node.child_by_field_name("functionDeclarationLeft") {
                    let mut cursor = left.walk();
                    for (index, child) in left.children(&mut cursor).enumerate() {
                        if index == 0 {
                            if top_level {
                                emit(Namespace::Value, None, child, Site::OwnModule, bound);
                            }
                        } else {
                            collect_pattern_names(child, source, bound);
                        }
                    }
                }
            }
            // Each name counts in all the declarations and in the body
            "let_in_expr" => {
                let mut cursor = node.walk();
                for declaration in node.children_by_field_name("valueDeclaration", &mut cursor) {
                    bound.extend(bound_names(declaration, source));
                }
            }
            "anonymous_function_expr" => {
                let mut cursor = node.walk();
                for param in node.children_by_field_name("param", &mut cursor) {
                    collect_pattern_names(param, source, bound);
                }
            }
            "case_of_branch" => {
                if let Some(pattern) = node.child_by_field_name("pattern") {
                    collect_pattern_names(pattern, source, bound);
                }
            }
            _ => {}
        }

        if bound.len() > depth {
            stack.push(WalkStep::Truncate(depth));
        }
        let kind = node.kind();
        children_buf.clear();
        let mut cursor = node.walk();
        children_buf.extend(node.children(&mut cursor));
        for child in children_buf.drain(..).rev() {
            stack.push(WalkStep::Visit(child, Some(kind)));
        }
    }
}

/// What the rename of a target finds in one module.
#[derive(Default)]
struct Findings {
    /// The uses of the target that are written without a qualifier, each with
    /// the local bindings in force there
    unqualified: Vec<(Range, Vec<String>)>,
    /// The uses of the target that are written with a qualifier, each with it
    qualified: Vec<(Range, String)>,
    /// Every place that names the target
    uses: Vec<Range>,
    /// Uses of the new name that no local binding holds, each with its qualifier
    new_name_uses: Vec<(Range, Option<String>)>,
}

/// A top-level name that a module is to declare
pub(super) struct NewName<'a> {
    pub(super) module: &'a str,
    pub(super) name: &'a str,
    pub(super) namespace: Namespace,
    /// What a refusal calls it
    pub(super) what: &'a str,
    /// Whether the module lets it out
    pub(super) exposed: bool,
    /// Whether an import of the module brings it in bare
    pub(super) bare_by: &'a (dyn Fn(&ImportInfo) -> bool + Sync),
    /// The module that has it now, whose uses go along
    pub(super) moves_from: Option<&'a str>,
}

/// One module as the resolver sees it, with the syntax tree and the text that
/// the index holds for it
pub(super) struct ModuleView<'w> {
    pub(super) module: &'w ElmModule,
    pub(super) uri: Url,
    pub(super) tree: Arc<tree_sitter::Tree>,
    pub(super) source: Arc<str>,
}

/// The places in one module that name a target
pub struct ModuleUses {
    pub uri: Url,
    /// Each place, and whether it is the name in the target's declaration
    pub places: Vec<(Range, bool)>,
}

/// The places in one module that name any of several targets, with the text
/// and the syntax tree that they were read from
pub struct ModuleUsesOfEach {
    pub uri: Url,
    pub module_name: String,
    pub source: Arc<str>,
    pub tree: Arc<tree_sitter::Tree>,
    /// Each place, the index of the target that it names, and whether it is
    /// the name in that target's declaration
    pub places: Vec<(usize, Range, bool)>,
    /// For each variant that the module names and the project or the core
    /// library declares, by where its name begins, all the variants of its type
    pub variants_of: BTreeMap<Position, Vec<String>>,
}

/// The parent of the name at this place
pub(super) fn holder_of<'t>(
    tree: &'t tree_sitter::Tree,
    range: &Range,
) -> Option<tree_sitter::Node<'t>> {
    let point = |position: Position| {
        tree_sitter::Point::new(position.line as usize, position.character as usize)
    };
    tree.root_node()
        .descendant_for_point_range(point(range.start), point(range.end))?
        .parent()
}

/// Whether the name at this place is the one that a top-level declaration
/// declares, rather than a use or an entry of an exposing list
fn is_declared_at(tree: &tree_sitter::Tree, range: &Range) -> bool {
    holder_of(tree, range).is_some_and(|parent| {
        matches!(
            parent.kind(),
            "type_declaration"
                | "type_alias_declaration"
                | "union_variant"
                | "port_annotation"
                | "function_declaration_left"
        )
    })
}

/// Whether the position lies in the range. Its end counts, so a cursor right
/// behind the last letter of a name still names it.
fn contains(range: &Range, position: Position) -> bool {
    range.start <= position && position <= range.end
}

/// Whether `module` is one of Elm's 11 implicitly imported core modules.
pub(super) fn is_default_import_module(module: &str) -> bool {
    matches!(
        module,
        "Basics"
            | "List"
            | "Maybe"
            | "Result"
            | "String"
            | "Char"
            | "Tuple"
            | "Debug"
            | "Platform"
            | "Platform.Cmd"
            | "Platform.Sub"
    )
}

impl Workspace {
    /// The top-level names declared by every non-Evergreen project module,
    /// built from the already-indexed symbols without parsing syntax trees.
    pub(super) fn all_declarations(&self) -> Declarations<'_> {
        Declarations::of_modules(
            self.modules
                .values()
                .filter(|module| !module.is_evergreen()),
        )
    }

    /// Parse a single non-Evergreen project module at `path`.
    pub(super) fn module_view_at(
        &self,
        path: &std::path::Path,
    ) -> anyhow::Result<Option<ModuleView<'_>>> {
        let Some(module) = self.find_module_by_path(path) else {
            return Ok(None);
        };
        if module.is_evergreen() {
            return Ok(None);
        }
        let Ok(uri) = Url::from_file_path(&module.path) else {
            return Ok(None);
        };
        if let Some((tree, source)) = self.parse_uri(uri.as_str()) {
            return Ok(Some(ModuleView {
                module,
                uri,
                tree,
                source,
            }));
        }
        let source: Arc<str> = Arc::from(std::fs::read_to_string(&module.path)?);
        let tree = Arc::new(
            self.parser
                .parse(&source)
                .ok_or_else(|| anyhow::anyhow!("{} could not be parsed", module.path.display()))?,
        );
        Ok(Some(ModuleView {
            module,
            uri,
            tree,
            source,
        }))
    }

    /// Stream the non-Evergreen project modules that `related` accepts and that
    /// spell one of `names`, in path order, parsing one syntax tree per worker
    /// thread and dropping it as soon as `f` finishes so bulk operations stay
    /// low-memory. A view holds the module's header and the declarations that
    /// spell one of the names, each on its own lines: blank lines stand for the
    /// others, which take most of the time to parse.
    pub(super) fn map_modules_spelling<T: Send>(
        &self,
        names: &[&str],
        related: impl Fn(&ElmModule) -> bool,
        f: impl Fn(&ModuleView<'_>) -> T + Sync,
    ) -> anyhow::Result<Vec<T>> {
        let spells = |source: &str| names.iter().any(|name| contains_whole_word(source, name));
        let mut candidates: Vec<(&ElmModule, Url, Arc<str>)> = Vec::new();
        for (module, uri) in self.iter_non_evergreen_modules() {
            if !related(module) {
                continue;
            }
            let source: Arc<str> = match self.source_arc(uri.as_str()) {
                Some(source) => source,
                None => Arc::from(std::fs::read_to_string(&module.path)?),
            };
            if spells(&source) {
                candidates.push((module, uri, source));
            }
        }
        // What the last request read stays for the next one
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        candidates.sort_by(|a, b| a.0.path.cmp(&b.0.path));
        let keep = candidates.len() <= SPELLING_MODULES_KEPT;
        let kept = match self.spelling.lock() {
            Ok(mut last) if last.names == names => std::mem::take(&mut last.modules),
            _ => HashMap::new(),
        };

        let results = in_parallel(&candidates, |(module, uri, whole)| {
            let known = kept
                .get(uri)
                .filter(|known| Arc::ptr_eq(&known.whole, whole));
            let reduced = match known {
                Some(known) => known.clone(),
                None => {
                    let source = match keep_declarations(whole, spells) {
                        Some(kept) => Arc::from(kept),
                        None => Arc::clone(whole),
                    };
                    let tree = self.parser.parse(&source).ok_or_else(|| {
                        anyhow::anyhow!("{} could not be parsed", module.path.display())
                    })?;
                    Reduced {
                        whole: Arc::clone(whole),
                        source,
                        tree: Arc::new(tree),
                    }
                }
            };
            let view = ModuleView {
                module,
                uri: uri.clone(),
                tree: Arc::clone(&reduced.tree),
                source: Arc::clone(&reduced.source),
            };
            let result = f(&view);
            anyhow::Ok((result, keep.then_some((view.uri, reduced))))
        });
        let mut out = Vec::with_capacity(results.len());
        let mut modules = HashMap::new();
        for item in results {
            let (result, reduced) = item?;
            out.push(result);
            modules.extend(reduced);
        }
        if let Ok(mut last) = self.spelling.lock() {
            last.names = names.iter().map(|name| name.to_string()).collect();
            last.modules = modules;
        }
        Ok(out)
    }

    /// Whether `module` lets other modules see the name. For a package module
    /// the index knows its declarations and not its exposing list, and a
    /// package exposes its constructors through types the index does not
    /// list them with.
    pub(super) fn module_exposes(
        &self,
        declared: &Declarations,
        module: &str,
        namespace: Namespace,
        name: &str,
    ) -> bool {
        let Some(own) = declared.get(module) else {
            if namespace == Namespace::Constructor {
                return !self.package_types_of(module, name).is_empty();
            }
            let qualified = format!("{}.{}", module, name);
            return self
                .external_symbols()
                .get(&qualified)
                .is_some_and(|symbols| {
                    symbols.iter().any(|symbol| match namespace {
                        Namespace::Value => {
                            matches!(symbol.kind, SymbolKind::FUNCTION | SymbolKind::INTERFACE)
                        }
                        Namespace::Type => {
                            matches!(symbol.kind, SymbolKind::ENUM | SymbolKind::STRUCT)
                        }
                        Namespace::Constructor => false,
                    })
                });
        };
        let exposing = match self.modules.get(module) {
            Some(elm_module) => &elm_module.exposing,
            None => return false,
        };
        match exposing {
            ExposingInfo::All => own.has(namespace, name),
            ExposingInfo::Explicit(listed) => exposed_in(listed, own, namespace, name),
        }
    }

    /// Whether the module may expose the name: it does, or the index has not
    /// read the module and cannot tell.
    pub(super) fn module_may_expose(
        &self,
        declared: &Declarations,
        module: &str,
        namespace: Namespace,
        name: &str,
    ) -> bool {
        self.module_exposes(declared, module, namespace, name)
            || !(declared.contains_key(module) || self.is_package_module(module))
    }

    /// Whether an import makes the name usable without a qualifier.
    pub(super) fn import_exposes(
        &self,
        declared: &Declarations,
        import: &ImportInfo,
        namespace: Namespace,
        name: &str,
    ) -> bool {
        match &import.exposing {
            ExposingInfo::All => {
                self.module_exposes(declared, &import.module_name, namespace, name)
            }
            ExposingInfo::Explicit(listed) => match declared.get(&import.module_name) {
                Some(own) => exposed_in(listed, own, namespace, name),
                None if namespace == Namespace::Constructor => self
                    .package_types_of(&import.module_name, name)
                    .iter()
                    .any(|of| {
                        listed.iter().any(|entry| {
                            // A record alias is its constructor, and needs no (..)
                            entry.strip_suffix("(..)") == Some(of) || (of == name && entry == of)
                        })
                    }),
                None => exposed_in(listed, &Declared::default(), namespace, name),
            },
        }
    }

    /// The module that a name resolves to, or `None` for a local binding and
    /// for a name the index cannot place, such as one of the default imports.
    pub(super) fn resolve_occurrence<'v>(
        &self,
        declared: &Declarations,
        view: &'v ModuleView,
        occurrence: &Occurrence<'v>,
        bound: &[&str],
    ) -> Option<&'v str> {
        let own = &view.module.module_name;
        match occurrence.site {
            Site::OwnModule => return Some(own),
            Site::ImportOf(module) => return Some(module),
            Site::Use => {}
        }
        let imports = &view.module.imports;
        if let Some(qualifier) = occurrence.qualifier {
            // An alias replaces the module's name as its qualifier. Two
            // imports can share an alias, and then the one that exposes the
            // name is meant. One of the default imports can share it too, as
            // `List` with `import List.Extra as List`.
            let goes_by = |import: &&ImportInfo| import.qualifier() == qualifier;
            let exposes = |import: &&ImportInfo| {
                self.module_exposes(
                    declared,
                    &import.module_name,
                    occurrence.namespace,
                    occurrence.name,
                )
            };
            let first = imports.iter().find(goes_by)?;
            return match imports.iter().filter(goes_by).find(exposes) {
                Some(import) => Some(&import.module_name),
                None => {
                    let may_be_of_the_first = self.module_may_expose(
                        declared,
                        &first.module_name,
                        occurrence.namespace,
                        occurrence.name,
                    );
                    let of_a_default_import = super::default_import_infos()
                        .iter()
                        .filter(goes_by)
                        .any(|import| exposes(&import) || !may_be_of_the_first);
                    (!of_a_default_import).then_some(&first.module_name)
                }
            };
        }
        if occurrence.is_local(bound) {
            return None;
        }
        // A top-level declaration takes precedence over what imports expose
        if declared
            .get(own.as_str())
            .is_some_and(|own| own.has(occurrence.namespace, occurrence.name))
        {
            return Some(own);
        }
        imports
            .iter()
            .find(|import| {
                self.import_exposes(declared, import, occurrence.namespace, occurrence.name)
            })
            .map(|import| import.module_name.as_str())
    }

    /// Whether a type of the module is a record alias, whose constructor is
    /// the alias itself. A variant called like its type, as in
    /// `type Email = Email String`, is a name of its own that a rename of the
    /// type leaves alone.
    pub fn is_record_alias(&self, module: &str, type_name: &str) -> bool {
        self.modules.get(module).is_some_and(|elm_module| {
            elm_module
                .symbols
                .iter()
                .any(|sym| sym.name == type_name && sym.is_record_alias)
        })
    }

    /// The places that a rename of the target to `new_name` changes: every
    /// place that names the target, its declaration and its entries in
    /// exposing lists among them, in a fixed order. `Err` holds the reason
    /// when the rename would make a name mean something else than it does
    /// now, which names the file and line. Such a rename can compile and still
    /// be wrong, so it must not be done.
    pub fn rename_references(
        &self,
        target: &Target,
        new_name: &str,
    ) -> anyhow::Result<Result<Vec<Location>, String>> {
        let declared = self.all_declarations();
        let target_is_default = is_default_import_module(target.module);
        let scanned = self.map_modules_spelling(
            &[target.name, new_name],
            |module| target_is_default || module.names(target.module),
            |view| {
                let found = self.resolve_target_in_one(view, &declared, target, new_name);
                let home_shadow = if view.module.module_name == target.module
                    && target.namespace == Namespace::Value
                {
                    local_binding(view.tree.root_node(), &view.source, &|name| {
                        name == new_name
                    })
                    .map(range_of)
                } else {
                    None
                };
                (view.module.module_name.clone(), view.uri.clone(), found, home_shadow)
            },
        )?;
        if let Some(reason) = self.rename_conflict(&scanned, &declared, target, new_name) {
            return Ok(Err(reason));
        }
        Ok(Ok(scanned
            .into_iter()
            .flat_map(|(_, uri, found, _)| {
                let locate = move |range| Location::new(uri.clone(), range);
                found.uses.into_iter().map(locate)
            })
            .collect()))
    }

    /// The top-level declaration of the project that the name at this place
    /// resolves to: its module, its name and its namespace. `None` for a
    /// local variable, a field, a name of a package and a place that names
    /// nothing.
    pub fn target_at(
        &self,
        uri: &Url,
        position: Position,
    ) -> anyhow::Result<Option<(String, String, Namespace)>> {
        let path = match uri.to_file_path() {
            Ok(p) => p,
            Err(_) => return Ok(None),
        };
        let Some(module) = self.find_module_by_path(&path) else {
            return Ok(None);
        };
        if module.is_evergreen() {
            return Ok(None);
        }
        let Some((tree, source)) = self.parse_uri(uri.as_str()) else {
            return Ok(None);
        };
        let declared = self.all_declarations();
        let view = ModuleView {
            module,
            uri: uri.clone(),
            tree,
            source,
        };
        let mut found = None;
        let mut visit = |occurrence: Occurrence, bound: &[&str]| {
            if found.is_some() || !contains(&occurrence.range, position) {
                return;
            }
            found = self
                .resolve_occurrence(&declared, &view, &occurrence, bound)
                .filter(|module| {
                    declared
                        .get(module)
                        .is_some_and(|own| own.has(occurrence.namespace, occurrence.name))
                })
                .map(|module| {
                    (
                        module.to_string(),
                        occurrence.name.to_string(),
                        occurrence.namespace,
                    )
                });
        };
        walk(
            view.tree.root_node(),
            &view.source,
            &mut Vec::new(),
            &mut visit,
        );
        Ok(found)
    }

    /// Every place that names the target, its declaration and its entries in
    /// exposing lists among them, module by module in the order of their
    /// paths. A use that the compiler resolves to something else, such as a
    /// namesake in another module, a local variable or a string, is none.
    pub fn uses_of(&self, target: &Target) -> anyhow::Result<Vec<ModuleUses>> {
        self.map_uses_of_each(std::slice::from_ref(target), |module| ModuleUses {
            uri: module.uri.clone(),
            places: module
                .places
                .iter()
                .map(|(_, range, is_declaration)| (*range, *is_declaration))
                .collect(),
        })
    }

    /// Stream each module naming any of `targets`, calling `f` while its syntax
    /// tree is live on the worker thread and dropping the tree immediately.
    pub fn map_uses_of_each<T: Send>(
        &self,
        targets: &[Target],
        f: impl Fn(&ModuleUsesOfEach) -> T + Sync,
    ) -> anyhow::Result<Vec<T>> {
        let declared = self.all_declarations();
        let any_default = targets.iter().any(|t| is_default_import_module(t.module));
        let wanted: HashMap<(Namespace, &str), usize> = targets
            .iter()
            .enumerate()
            .map(|(index, target)| ((target.namespace, target.name), index))
            .collect();
        let names: Vec<&str> = targets.iter().map(|target| target.name).collect();
        let items = self.map_modules_spelling(
            &names,
            |module| any_default || targets.iter().any(|target| module.names(target.module)),
            |view| {
                let mut places = Vec::new();
                let mut variants_of = BTreeMap::new();
                let mut visit = |occurrence: Occurrence, bound: &[&str]| {
                    let target = wanted.get(&(occurrence.namespace, occurrence.name));
                    let is_constructor = occurrence.namespace == Namespace::Constructor;
                    if target.is_none() && !is_constructor {
                        return;
                    }
                    let module = self.resolve_occurrence(&declared, view, &occurrence, bound);
                    if is_constructor {
                        let variants = match module.and_then(|module| declared.get(module)) {
                            Some(own) => own.variants_alongside(occurrence.name).cloned(),
                            None => core_variants(module.or(occurrence.qualifier), occurrence.name),
                        };
                        if let Some(variants) = variants {
                            variants_of.insert(occurrence.range.start, variants);
                        }
                    }
                    if let Some(&index) = target.filter(|at| module == Some(targets[**at].module)) {
                        let is_declaration = is_declared_at(&view.tree, &occurrence.range);
                        places.push((index, occurrence.range, is_declaration));
                    }
                };
                walk(
                    view.tree.root_node(),
                    &view.source,
                    &mut Vec::new(),
                    &mut visit,
                );
                if places.is_empty() {
                    return None;
                }
                let module_uses = ModuleUsesOfEach {
                    places,
                    uri: view.uri.clone(),
                    module_name: view.module.module_name.clone(),
                    source: Arc::clone(&view.source),
                    tree: Arc::clone(&view.tree),
                    variants_of,
                };
                Some(f(&module_uses))
            },
        )?;
        Ok(items.into_iter().flatten().collect())
    }

    /// Why renaming the target to `new_name` would change what a name means:
    /// a use of the target would come to mean something else, or a use of
    /// something else would come to mean the target.
    fn rename_conflict(
        &self,
        scanned: &[(String, Url, Findings, Option<Range>)],
        declared: &Declarations,
        target: &Target,
        new_name: &str,
    ) -> Option<String> {
        let what = match target.namespace {
            Namespace::Value => "function",
            Namespace::Type => "type",
            Namespace::Constructor => "variant",
        };
        let target_is_exposed =
            self.module_exposes(declared, target.module, target.namespace, target.name);
        for (module_name, _, found, home_shadow) in scanned {
            let Some(module) = self.modules.get(module_name) else {
                continue;
            };
            let own = declared.get(&module.module_name);
            let is_home = module.module_name == target.module;
            let declares_new_name = own.is_some_and(|own| own.has(target.namespace, new_name));

            if is_home && declares_new_name {
                return Some(format!(
                    "{} already declares a {} {}",
                    module.module_name, what, new_name
                ));
            }
            // Elm takes a local variable of the name of a top-level value of
            // its own module for an error, wherever it stands
            if let Some(range) = home_shadow {
                return Some(format!(
                    "at {} a local {} would shadow the renamed {}, which Elm does not allow",
                    self.place(&module.path, range),
                    new_name,
                    what
                ));
            }
            for (range, bound) in &found.unqualified {
                if target.namespace == Namespace::Value && bound.iter().any(|name| name == new_name)
                {
                    return Some(format!(
                        "at {} a local {} would hide the renamed {}",
                        self.place(&module.path, range),
                        new_name,
                        what
                    ));
                }
                if is_home {
                    continue;
                }
                if declares_new_name {
                    return Some(format!(
                        "at {} {} would name the {} that {} declares",
                        self.place(&module.path, range),
                        new_name,
                        new_name,
                        module.module_name
                    ));
                }
                if let Some(other) = self.also_given(
                    declared,
                    module,
                    target.module,
                    target.namespace,
                    new_name,
                    None,
                ) {
                    return Some(format!("at {} {}", self.place(&module.path, range), other));
                }
            }
            for (range, qualifier) in &found.qualified {
                if let Some(other) = self.also_given(
                    declared,
                    module,
                    target.module,
                    target.namespace,
                    new_name,
                    Some(qualifier),
                ) {
                    return Some(format!("at {} {}", self.place(&module.path, range), other));
                }
            }
            // Where the renamed target is visible unqualified, a use of the new
            // name that means something else now would mean the target then. A
            // module's own declaration of the new name keeps its uses.
            let sees_target = is_home
                || module.imports.iter().any(|import| {
                    import.module_name == target.module
                        && self.import_exposes(declared, import, target.namespace, target.name)
                });
            if sees_target && (is_home || !declares_new_name) {
                let bare = found.new_name_uses.iter().find(|(_, of)| of.is_none());
                if let Some((range, _)) = bare {
                    return Some(format!(
                        "at {} {} names something else, which the renamed {} would take the place of",
                        self.place(&module.path, range),
                        new_name,
                        what
                    ));
                }
            }
            for (range, qualifier) in &found.new_name_uses {
                let Some(qualifier) = qualifier.as_deref().filter(|_| target_is_exposed) else {
                    continue;
                };
                if self.becomes_ambiguous(
                    declared,
                    module,
                    target.module,
                    target.namespace,
                    new_name,
                    qualifier,
                ) {
                    return Some(format!(
                        "at {} {}.{} names something else, and would be the renamed {} as well",
                        self.place(&module.path, range),
                        qualifier,
                        new_name,
                        what
                    ));
                }
            }
        }
        None
    }

    /// What `name`, written with the qualifier or bare, would mean in `module` beside the
    /// name that `home` is to expose: the compiler takes a name that two imports give for
    /// ambiguous
    pub(super) fn also_given(
        &self,
        declared: &Declarations,
        module: &ElmModule,
        home: &str,
        namespace: Namespace,
        name: &str,
        qualifier: Option<&str>,
    ) -> Option<String> {
        let gives = |import: &&ImportInfo| {
            import.module_name != home
                && match qualifier {
                    Some(qualifier) => import.qualifier() == qualifier,
                    None => self.import_exposes(declared, import, namespace, name),
                }
        };
        let defaults = super::default_import_infos();
        let other = module
            .imports
            .iter()
            .filter(gives)
            .find(|import| self.module_may_expose(declared, &import.module_name, namespace, name))
            .or_else(|| {
                defaults.iter().filter(gives).find(|import| {
                    self.module_exposes(declared, &import.module_name, namespace, name)
                })
            });
        let source = match other {
            Some(import) => format!("the import of {} exposes", import.module_name),
            // Where the index has not read the core library
            None if qualifier.is_none() && super::is_core_default_name(name, namespace) => {
                "Elm's default imports expose".to_string()
            }
            None => return None,
        };
        let written = match qualifier {
            Some(qualifier) => format!("{}.{}", qualifier, name),
            None => name.to_string(),
        };
        Some(format!(
            "{} would also be the {} that {}",
            written, name, source
        ))
    }

    /// Whether `qualifier.name`, which `module` writes already for something else, would name
    /// something of `home` too once that exposes the name: both go by the qualifier there
    fn becomes_ambiguous(
        &self,
        declared: &Declarations,
        module: &ElmModule,
        home: &str,
        namespace: Namespace,
        name: &str,
        qualifier: &str,
    ) -> bool {
        let defaults = super::default_import_infos();
        let goes_by = |import: &&ImportInfo| import.qualifier() == qualifier;
        let is_home = |import: &ImportInfo| import.module_name == home;
        module.imports.iter().filter(goes_by).any(is_home)
            && module
                .imports
                .iter()
                .chain(&defaults)
                .filter(goes_by)
                .any(|import| {
                    !is_home(import)
                        && self.module_may_expose(declared, &import.module_name, namespace, name)
                })
    }

    /// Why `new` cannot come to stand in its module: a module writes the name already for
    /// something else, which it would no longer mean, or not alone. A use that means nothing
    /// yet, as one written ahead of the declaration, is no reason.
    pub(super) fn new_name_conflict(
        &self,
        declared: &Declarations,
        new: &NewName,
    ) -> anyhow::Result<Option<String>> {
        let found = self.map_modules_spelling(
            &[new.name],
            |module| module.names(new.module),
            |view| {
                let module = view.module;
                let is_home = module.module_name == new.module;
                let declares_it = declared
                    .get(&module.module_name)
                    .is_some_and(|own| own.has(new.namespace, new.name));
                let sees_bare = is_home
                    || (!declares_it
                        && module.imports.iter().any(|import| {
                            import.module_name == new.module && (new.bare_by)(import)
                        }));
                let mut reason = None;
                let mut visit = |occurrence: Occurrence, bound: &[&str]| {
                    if reason.is_some()
                        || occurrence.namespace != new.namespace
                        || occurrence.name != new.name
                        || occurrence.site != Site::Use
                        || occurrence.is_local(bound)
                    {
                        return;
                    }
                    let resolved = self.resolve_occurrence(declared, view, &occurrence, bound);
                    if new.moves_from.is_some() && resolved == new.moves_from {
                        return;
                    }
                    let (written, taken) = match occurrence.qualifier {
                        Some(qualifier) => (
                            format!("{}.{}", qualifier, new.name),
                            new.exposed
                                && self.becomes_ambiguous(
                                    declared,
                                    module,
                                    new.module,
                                    new.namespace,
                                    new.name,
                                    qualifier,
                                ),
                        ),
                        None => (
                            new.name.to_string(),
                            sees_bare
                                && (resolved.is_some()
                                    || super::is_core_default_name(new.name, new.namespace)),
                        ),
                    };
                    if taken {
                        let (before, after) = if is_home {
                            ("which the", "would take the place of")
                        } else {
                            ("and would be the", "as well")
                        };
                        reason = Some(format!(
                            "at {} {} names something else, {} {} {}",
                            self.place(&module.path, &occurrence.range),
                            written,
                            before,
                            new.what,
                            after
                        ));
                    }
                };
                walk(
                    view.tree.root_node(),
                    &view.source,
                    &mut Vec::new(),
                    &mut visit,
                );
                reason
            },
        )?;
        Ok(found.into_iter().flatten().next())
    }

    fn resolve_target_in_one(
        &self,
        view: &ModuleView,
        declared: &Declarations,
        target: &Target,
        new_name: &str,
    ) -> Findings {
        let mut found = Findings::default();
        let mut visit = |occurrence: Occurrence, bound: &[&str]| {
            if occurrence.namespace != target.namespace {
                return;
            }
            if occurrence.name == new_name
                && occurrence.site == Site::Use
                && !occurrence.is_local(bound)
            {
                let qualifier = occurrence.qualifier.map(str::to_string);
                found.new_name_uses.push((occurrence.range, qualifier));
            }
            if occurrence.name != target.name {
                return;
            }
            if self.resolve_occurrence(declared, view, &occurrence, bound) != Some(target.module) {
                return;
            }
            match occurrence.qualifier {
                Some(qualifier) => found
                    .qualified
                    .push((occurrence.range, qualifier.to_string())),
                None if occurrence.site == Site::Use => found.unqualified.push((
                    occurrence.range,
                    bound.iter().map(|name| name.to_string()).collect(),
                )),
                None => {}
            }
            found.uses.push(occurrence.range);
        };
        walk(
            view.tree.root_node(),
            &view.source,
            &mut Vec::new(),
            &mut visit,
        );
        found
    }
}

/// Whether an explicit exposing list lets the name out of a module that
/// declares `own`. `Type(..)` lets out the type and its variants, and a record
/// alias lets out its constructor under its own name.
fn exposed_in(listed: &[String], own: &Declared, namespace: Namespace, name: &str) -> bool {
    match namespace {
        Namespace::Value => listed.iter().any(|entry| entry == name),
        Namespace::Type => listed
            .iter()
            .any(|entry| entry == name || entry.strip_suffix("(..)") == Some(name)),
        Namespace::Constructor => listed.iter().any(|entry| {
            let (type_name, all) = match entry.strip_suffix("(..)") {
                Some(type_name) => (type_name, true),
                None => (entry.as_str(), false),
            };
            own.constructors_of
                .get(type_name)
                .is_some_and(|constructors| {
                    constructors.iter().any(|constructor| constructor == name)
                        && (all || own.record_aliases.contains(type_name))
                })
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{fixture_sources, project, uri_of};
    use super::*;
    use crate::elm_scan::scan_elm_decls;
    use crate::parser::ElmParser;

    /// Every occurrence of the name, with the local names in force there
    fn occurrences(source: &str, name: &str) -> Vec<String> {
        let tree = ElmParser::new().parse(source).unwrap();
        let mut found = Vec::new();
        let mut visit = |occurrence: Occurrence, bound: &[&str]| {
            if occurrence.name == name {
                found.push(format!("{:?} {:?}", occurrence, bound));
            }
        };
        walk(tree.root_node(), source, &mut Vec::new(), &mut visit);
        found
    }

    #[test]
    fn a_module_without_its_other_declarations_names_the_same() {
        let mut compared = 0;
        for (place, source) in fixture_sources() {
            if place.ends_with("BROKEN") {
                continue;
            }
            let Some(decls) = scan_elm_decls(&source) else {
                continue;
            };
            for name in decls
                .entries
                .iter()
                .map(|entry| entry.name.as_str())
                .step_by(7)
            {
                let spells = |part: &str| contains_whole_word(part, name);
                let Some(kept) = keep_declarations(&source, spells) else {
                    continue;
                };
                assert_eq!(kept.lines().count(), source.lines().count(), "{place}");
                assert_eq!(
                    occurrences(&kept, name),
                    occurrences(&source, name),
                    "{name} in {place}"
                );
                compared += 1;
            }
        }
        assert!(compared > 10, "{compared} names");
    }

    #[test]
    fn a_change_of_a_file_changes_what_the_next_request_finds() {
        let a = "module A exposing (..)\n\n\none = 1\n\n\ntwo = one\n";
        let b = "module B exposing (..)\n\nimport A\n\n\nthree = A.one\n";
        let (dir, mut workspace) = project(&[("A.elm", a), ("B.elm", b)]);
        let target = Target {
            module: "A",
            name: "one",
            namespace: Namespace::Value,
        };
        let lines = |workspace: &Workspace| -> Vec<u32> {
            let modules = workspace.uses_of(&target).unwrap();
            let places = modules.iter().flat_map(|module| &module.places);
            places.map(|(range, _)| range.start.line).collect()
        };
        assert_eq!(lines(&workspace), [3, 6, 5]);
        assert_eq!(lines(&workspace), [3, 6, 5]);
        workspace.update_file(
            &uri_of(&dir, "B.elm"),
            &b.replace("three", "\nfour = A.one\n\nthree"),
        );
        assert_eq!(lines(&workspace), [3, 6, 6, 8]);
        workspace.update_file(&uri_of(&dir, "A.elm"), &a.replace("two = one", "two = 2"));
        assert_eq!(lines(&workspace), [3, 6, 8]);
    }
}
