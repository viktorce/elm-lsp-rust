//! The packages that a project depends on, looked at where a question needs
//! one of their modules.
//!
//! A project's packages hold more code than the project for the most part,
//! and few questions are about any of it. So nothing is read of them when the
//! index is built. A question about a module reads that module, whose path
//! spells its name, and a question about a name parses the files whose text
//! may declare it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use tower_lsp::lsp_types::Url;
use walkdir::WalkDir;

use crate::module_header::{self, ExposingInfo};
use crate::parallel;
use crate::parser::{parse_elm, ElmParser};
use crate::type_checker::IndexedFile;
use crate::workspace::{Declarations, GlobalSymbol};

/// The modules of the packages, listed the first time one is asked for
#[derive(Default)]
pub struct Packages {
    /// The source directory of each package
    directories: Vec<PathBuf>,
    listed: OnceLock<Listed>,
}

#[derive(Default)]
struct Listed {
    modules: Vec<PackageModule>,
    /// Where the modules of a name are. Two packages can have one of the same.
    by_name: HashMap<String, Vec<usize>>,
    by_uri: HashMap<String, usize>,
}

/// A module of a package. What is worked out of it is kept, as the files of
/// a package do not change.
pub struct PackageModule {
    name: String,
    path: PathBuf,
    uri: Arc<Url>,
    source: OnceLock<Option<Arc<str>>>,
    facts: OnceLock<Option<Facts>>,
    file: OnceLock<Option<IndexedFile>>,
}

/// What a module says of itself, without the syntax tree it was read from
struct Facts {
    exposing: ExposingInfo,
    declarations: Arc<Declarations>,
    symbols: Vec<GlobalSymbol>,
}

impl PackageModule {
    fn at(directory: &Path, path: PathBuf) -> Option<Self> {
        let name = path
            .strip_prefix(directory)
            .ok()?
            .with_extension("")
            .components()
            .map(|part| part.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(".");
        Some(Self {
            name,
            uri: Arc::new(Url::from_file_path(&path).ok()?),
            path,
            source: OnceLock::new(),
            facts: OnceLock::new(),
            file: OnceLock::new(),
        })
    }

    pub fn uri(&self) -> &str {
        self.uri.as_str()
    }

    fn source(&self) -> Option<&Arc<str>> {
        self.source
            .get_or_init(|| std::fs::read_to_string(&self.path).ok().map(Arc::from))
            .as_ref()
    }

    /// The file for the type checker, which keeps its syntax tree
    pub fn file(&self) -> Option<&IndexedFile> {
        self.file
            .get_or_init(|| self.source().cloned().map(IndexedFile::new))
            .as_ref()
    }

    fn facts(&self) -> Option<&Facts> {
        self.facts
            .get_or_init(|| {
                let source = self.source()?;
                let tree = parse_elm(source)?;
                let module_name: Arc<str> = Arc::from(self.name.as_str());
                Some(Facts {
                    exposing: module_header::exposing(&tree, source),
                    declarations: Arc::new(Declarations::of(&tree, source)),
                    symbols: ElmParser::new()
                        .extract_symbols(&tree, source)
                        .iter()
                        .map(|symbol| GlobalSymbol::of(symbol, &module_name, &self.uri))
                        .collect(),
                })
            })
            .as_ref()
    }

    pub fn exposing(&self) -> Option<&ExposingInfo> {
        self.facts().map(|facts| &facts.exposing)
    }

    pub(crate) fn declarations(&self) -> Option<&Arc<Declarations>> {
        self.facts().map(|facts| &facts.declarations)
    }

    fn declared<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a GlobalSymbol> {
        self.facts()
            .into_iter()
            .flat_map(|facts| &facts.symbols)
            .filter(move |symbol| symbol.name == name)
    }

    fn may_declare(&self, name: &str) -> bool {
        self.source()
            .is_some_and(|source| may_declare(source, name))
    }
}

/// Whether `source` writes `name` where a declaration of it would: behind
/// `type`, `type alias`, `port` or `let`, or first on a line and followed by an
/// `=`, on that line or on those below it that are indented further. Tells
/// the few files to parse for a name from those that only use it.
fn may_declare(source: &str, name: &str) -> bool {
    let in_a_word = |c: char| c.is_alphanumeric() || c == '_';
    source.match_indices(name).any(|(at, _)| {
        let (before, after) = (&source[..at], &source[at + name.len()..]);
        if !before.ends_with(char::is_whitespace) && !before.is_empty()
            || after.starts_with(in_a_word)
        {
            return false;
        }
        let line_start = before.rfind('\n').map_or(0, |end| end + 1);
        let words = before.trim_end();
        if words.len() > line_start || name.starts_with(char::is_uppercase) {
            return ["type", "alias", "port", "let"]
                .iter()
                .any(|keyword| words.ends_with(keyword));
        }
        let column = at - line_start;
        let mut lines = after.lines();
        let on_this_line = lines.next().unwrap_or_default();
        let below = lines.take_while(|line| {
            let text = line.trim_start();
            text.is_empty() || line.len() - text.len() > column
        });
        std::iter::once(on_this_line)
            .chain(below)
            .any(|line| line.contains('='))
    })
}

impl Packages {
    pub fn new(directories: Vec<PathBuf>) -> Self {
        Self {
            directories,
            listed: OnceLock::new(),
        }
    }

    fn listed(&self) -> &Listed {
        self.listed.get_or_init(|| {
            let mut listed = Listed::default();
            for directory in &self.directories {
                for entry in WalkDir::new(directory).into_iter().flatten() {
                    let path = entry.into_path();
                    if path.extension().is_none_or(|extension| extension != "elm") {
                        continue;
                    }
                    let Some(module) = PackageModule::at(directory, path) else {
                        continue;
                    };
                    let at = listed.modules.len();
                    listed.by_uri.insert(module.uri().to_string(), at);
                    listed
                        .by_name
                        .entry(module.name.clone())
                        .or_default()
                        .push(at);
                    listed.modules.push(module);
                }
            }
            listed
        })
    }

    fn named(&self, module: &str) -> impl DoubleEndedIterator<Item = &PackageModule> {
        let listed = self.listed();
        let places = listed.by_name.get(module).map_or(&[][..], Vec::as_slice);
        places.iter().map(|&at| &listed.modules[at])
    }

    /// The module of that name
    pub fn module(&self, name: &str) -> Option<&PackageModule> {
        self.named(name).next_back()
    }

    /// The module whose file is at `uri`
    pub fn module_at(&self, uri: &str) -> Option<&PackageModule> {
        let listed = self.listed();
        listed.by_uri.get(uri).map(|&at| &listed.modules[at])
    }

    /// The declaration of `name` in the module called `module`
    pub fn declaration_in(&self, module: &str, name: &str) -> Option<&GlobalSymbol> {
        self.named(module)
            .find_map(|module| module.facts()?.symbols.iter().find(|s| s.name == name))
    }

    /// The first declaration of `name` in any module
    pub fn declaration(&self, name: &str) -> Option<&GlobalSymbol> {
        self.listed()
            .modules
            .iter()
            .filter(|module| module.may_declare(name))
            .find_map(|module| module.facts()?.symbols.iter().find(|s| s.name == name))
    }

    /// Each declaration of `name`
    pub fn declarations<'a>(&'a self, name: &'a str) -> Vec<&'a GlobalSymbol> {
        parallel::map(&self.listed().modules, |module| {
            if module.may_declare(name) {
                module.declared(name).collect()
            } else {
                Vec::new()
            }
        })
        .into_iter()
        .flatten()
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn packages() -> (TempDir, Packages) {
        let dir = TempDir::new().unwrap();
        let one = dir.path().join("one");
        let two = dir.path().join("two");
        fs::create_dir_all(one.join("Json")).unwrap();
        fs::create_dir_all(&two).unwrap();
        fs::write(
            one.join("Json/Decode.elm"),
            "module Json.Decode exposing (Decoder, map)\n\n\ntype Decoder a\n    = Decoder a\n\n\nmap : Int -> Int\nmap n =\n    let\n        step =\n            1\n    in\n    n + step\n",
        )
        .unwrap();
        fs::write(
            two.join("Extra.elm"),
            "module Extra exposing (..)\n\nimport Json.Decode\n\n\nmapped =\n    Json.Decode.map 1\n",
        )
        .unwrap();
        (dir, Packages::new(vec![one, two]))
    }

    #[test]
    fn test_a_module_is_read_when_it_is_asked_for() {
        let (_dir, packages) = packages();
        assert!(packages.listed.get().is_none());

        let found = packages.declaration_in("Json.Decode", "map").unwrap();
        assert_eq!(&*found.module_name, "Json.Decode");
        assert_eq!(found.signature.as_deref(), Some("map : Int -> Int"));
        let extra = packages.module("Extra").unwrap();
        assert!(extra.source.get().is_none(), "nobody asked about it");
        assert!(packages.declaration_in("Extra", "map").is_none());
        assert!(packages.declaration_in("Missing", "map").is_none());

        let uri = extra.uri().to_string();
        assert_eq!(packages.module_at(&uri).unwrap().name, "Extra");
    }

    #[test]
    fn test_a_text_tells_where_it_may_declare_a_name() {
        let source = "module M exposing (..)\n\n\ntype alias\n    Point =\n    { x : Int }\n\n\nport send : Int -> Cmd msg\n\n\nrun first\n    second\n    =\n    let one = first in\n    let\n        two =\n            2\n    in\n    second\n\n\nlast =\n    run\n        one\n";
        for declared in ["Point", "send", "run", "one", "two", "last"] {
            assert!(may_declare(source, declared), "{declared}");
        }
        for used in ["first", "second", "Int", "Cmd", "x", "wo", "missing"] {
            assert!(!may_declare(source, used), "{used}");
        }
    }

    #[test]
    fn test_only_a_file_that_may_declare_a_name_is_parsed() {
        let (_dir, packages) = packages();
        let modules: Vec<&str> = packages
            .declarations("map")
            .iter()
            .map(|symbol| &*symbol.module_name)
            .collect();
        assert_eq!(modules, ["Json.Decode"]);
        let extra = packages.module("Extra").unwrap();
        assert!(
            extra.facts.get().is_none(),
            "`mapped` and `Json.Decode.map` declare no `map`"
        );
        // A function of a `let` is a symbol of the index as well
        assert!(packages.declaration("step").is_some());
        assert!(packages.declaration("missing").is_none());
    }
}
