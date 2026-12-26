---
name: elm-refactoring
description: Use the Elm LSP MCP tools (or cli.mjs) for Elm refactoring, navigation, diagnostics, and formatting.
---

# Elm LSP MCP tools

In Elm projects (has `elm.json`), use the direct refactoring tools instead of manual search-and-replace:
- `elm_rename(file, old_name, new_name, kind?, type?)`
- `elm_move_function(file, name, target)`
- `elm_add_variant(file, type, variant, args?, branches?)`
- `elm_remove_variant(file, name, type?)`
- `elm_remove_field(file, name, type?)`
- `elm_query({ action, params })` for `definition`, `references`, `symbols`, `diagnostics`, `format`, `code_actions`, `rename_file`, `move_file`, `notify_file_changed`, `erd`, `help`.

Without an MCP client, run `node /path/to/elm-lsp-rust/mcp-wrapper/cli.mjs <tool> --<arg> <val>`.

## Key rules

- Pass absolute file paths (except `move_file` `target`, which resolves from `elm.json` when relative).
- Omit `line`/`char` on refactoring tools to auto-find unambiguous declarations; when needed, `line` is 0-indexed and `char` counts UTF-8 bytes.
- `elm_add_variant` writes `Debug.todo` into every case that needs a branch. Pass `branches` only for your own code, one entry per case: `"AddDebug"`, `{ "AddCode": "expr" }`, or `{ "AddCodeWithImports": { "imports": ["Mod"], "code": "expr" } }`.
- Refactoring tools write directly to disk; leave string literals, comments, and non-Elm files untouched (`rename_file` and `move_file` do update the module's name in comments) and verify with the compiler (`diagnostics` on the entry module).
