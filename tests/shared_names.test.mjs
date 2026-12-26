/**
 * A file can import a module under a name that another import goes by too, as with
 * `import ListMore as List`, where List is a default import as well. A name that both expose is
 * ambiguous there, and so is a bare name that two imports expose. A refactoring that would give
 * a module such a name is refused, names the place and changes nothing.
 * Run with: node --test tests/*.test.mjs
 */

import assert from "node:assert/strict";
import { test } from "node:test";
import { mkdirSync, readFileSync, writeFileSync } from "fs";
import { join } from "path";
import { callTool, connect, REPO, tempDir } from "./support.mjs";

const ELM_JSON = readFileSync(join(REPO, "tests/fixture/elm.json"), "utf-8");

const LIST_MORE = 'module ListMore exposing (twice)\n\n\ntwice : String -> List String\ntwice it =\n    [ it, it ]\n';
const THING = "module ListMore exposing (Thing(..), first)\n\n\ntype Thing\n    = One\n    | Two\n\n\nfirst : Thing\nfirst =\n    One\n";
const HTML = "import Html\n";
const main = (imports, body) => `module Main exposing (main)\n\n${HTML}${imports}\n\n\nmain : Html.Html msg\nmain =\n    ${body}\n`;

const texts = (project, files) => Object.fromEntries(Object.keys(files).map((path) => [path, readFileSync(join(project, "src", path), "utf-8")]));

// A project with these files below src, which compiles, and a client of the server in it
async function projectOf(t, files) {
  const project = tempDir(t);
  mkdirSync(join(project, "src"));
  writeFileSync(join(project, "elm.json"), ELM_JSON);
  for (const [path, text] of Object.entries(files)) writeFileSync(join(project, "src", path), text);
  const client = await connect(t, { cwd: project });
  await assertCompiles(client, project);
  return { project, client };
}

async function assertCompiles(client, project) {
  assert.deepEqual(await callTool(client, "elm_diagnostics", { file_path: join(project, "src/Main.elm") }), { text: "No errors or warnings", isError: false });
}

const rename = (kind, old_name, new_name, file = "ListMore.elm") => ["elm_rename", { file, kind, old_name, new_name }];
const add = (variant) => ["elm_add_variant", { file: "ListMore.elm", type: "Thing", variant }];
const move = (name, file = "Other.elm") => ["elm_move_function", { file, name, target: "ListMore.elm" }];

async function call({ project, client }, [tool, { file, target, ...rest }]) {
  const at = (path) => join(project, "src", path);
  return callTool(client, tool, { file: at(file), ...(target ? { target: at(target) } : {}), ...rest });
}

const dropOf = (module) => `module ${module} exposing (drop)\n\n\ndrop : String -> String\ndrop text =\n    text ++ "."\n`;

const REFUSED = [
  {
    name: "a renamed function that the default import of its alias exposes too, where it is used",
    files: { "ListMore.elm": LIST_MORE, "Main.elm": main("import ListMore as List", 'Html.text (String.concat (List.twice "a"))') },
    call: rename("function", "twice", "drop"),
    reason: /at src\/Main\.elm:9 List\.drop would also be the drop that the import of List exposes/,
  },
  {
    name: "a renamed function whose new name a file writes for the default import",
    files: { "ListMore.elm": LIST_MORE, "Main.elm": main("import ListMore as List", 'Html.text (String.concat (List.drop 1 [ "a" ]))') },
    call: rename("function", "twice", "drop"),
    reason: /at src\/Main\.elm:9 List\.drop names something else, and would be the renamed function as well/,
  },
  {
    name: "a renamed function that a package module of its alias exposes too",
    files: { "ListMore.elm": LIST_MORE, "Main.elm": main("import Html as H\nimport ListMore as H", 'H.div [] (List.map H.text (H.twice "a"))') },
    call: rename("function", "twice", "text"),
    reason: /at src\/Main\.elm:10 H\.text would also be the text that the import of Html exposes/,
  },
  {
    name: "a renamed function that a project module of its alias exposes too",
    files: { "ListMore.elm": LIST_MORE, "Other.elm": dropOf("Other"), "Main.elm": main("import ListMore as L\nimport Other as L", 'Html.text (L.drop "a")') },
    call: rename("function", "twice", "drop"),
    reason: /at src\/Main\.elm:10 L\.drop names something else/,
  },
  {
    name: "a renamed function that a file writes bare, where Basics gives the new name",
    files: { "ListMore.elm": LIST_MORE, "Main.elm": main("import ListMore exposing (twice)", 'Html.text (String.concat (twice "a"))') },
    call: rename("function", "twice", "max"),
    reason: /at src\/Main\.elm:9 max would also be the max that the import of Basics exposes/,
  },
  {
    name: "a renamed variant whose new name a file writes for the default import",
    files: { "ListMore.elm": THING, "Main.elm": main("import ListMore as Maybe", 'Html.text (Maybe.withDefault "" (Maybe.Just "a"))') },
    call: rename("variant", "One", "Just"),
    reason: /at src\/Main\.elm:9 Maybe\.Just names something else, and would be the renamed variant as well/,
  },
  {
    name: "a new variant whose name a file writes for the default import",
    files: { "ListMore.elm": THING, "Main.elm": main("import ListMore as Maybe", 'Html.text (Maybe.withDefault "" (Maybe.Just "a"))') },
    call: add("Just"),
    reason: /at src\/Main\.elm:9 Maybe\.Just names something else, and would be the new variant as well/,
  },
  {
    name: "a new variant whose name the file of its type writes for another one",
    files: { "ListMore.elm": `${THING}\n\nmaybe : Maybe Int\nmaybe =\n    Just 1\n`, "Main.elm": main("import ListMore", 'Html.text (Debug.toString ListMore.first)') },
    call: add("Just"),
    reason: /at src\/ListMore\.elm:\d+ Just names something else, which the new variant would take the place of/,
  },
  {
    name: "a new variant whose name a file that sees the variants bare writes for another one",
    files: { "ListMore.elm": THING, "Main.elm": main("import ListMore exposing (Thing(..))", 'Html.text (Debug.toString ( One, Just 1 ))') },
    call: add("Just"),
    reason: /at src\/Main\.elm:9 Just names something else, and would be the new variant as well/,
  },
  {
    name: "a new variant whose branch would name another one as well",
    files: {
      "ListMore.elm": THING,
      "Main.elm": main("import ListMore exposing (Thing(..))", 'case ListMore.first of\n        One ->\n            Html.text "one"\n\n        Two ->\n            Html.text "two"'),
    },
    call: add("Ok"),
    reason: /at src\/Main\.elm:9 Ok would also be the Ok that the import of Result exposes/,
  },
  {
    name: "a renamed type whose new name a file writes for the default import",
    files: {
      "ListMore.elm": "module ListMore exposing (Thing)\n\n\ntype alias Thing =\n    Int\n",
      "Main.elm": `${main("import ListMore as Maybe", "Html.text (Debug.toString one)")}\n\none : Maybe.Maybe Int\none =\n    Just 1\n`,
    },
    call: rename("type", "Thing", "Maybe"),
    reason: /at src\/Main\.elm:12 Maybe\.Maybe names something else, and would be the renamed type as well/,
  },
  {
    name: "a moved function whose name a file writes for the default import of its new module's alias",
    files: { "ListMore.elm": LIST_MORE, "Other.elm": dropOf("Other"), "Main.elm": main("import ListMore as List", 'Html.text (String.concat (List.drop 1 (List.twice "a")))') },
    call: move("drop"),
    reason: /at src\/Main\.elm:9 List\.drop names something else, and would be the moved function as well/,
  },
  {
    name: "a moved function that the default import of its new module's alias exposes too, where it is used",
    files: { "ListMore.elm": LIST_MORE, "Other.elm": dropOf("Other"), "Main.elm": main("import ListMore as List\nimport Other", 'Html.text (String.concat (List.twice (Other.drop "a")))') },
    call: move("drop"),
    reason: /at src\/Main\.elm:10 List\.drop would also be the drop that the import of List exposes/,
  },
  {
    name: "a moved function whose name a file writes bare for another import",
    files: {
      "ListMore.elm": LIST_MORE,
      "Other.elm": dropOf("Other").replaceAll("drop", "text").replace("text text", "text it").replace("    text ++", "    it ++"),
      "Main.elm": "module Main exposing (main)\n\nimport Html exposing (Html, text)\nimport ListMore exposing (..)\n\n\nmain : Html msg\nmain =\n    text (String.concat (twice \"a\"))\n",
    },
    call: move("text"),
    reason: /at src\/Main\.elm:9 text names something else, and would be the moved function as well/,
  },
  {
    name: "a moved function that its old module calls, where Basics gives its name",
    files: {
      "ListMore.elm": LIST_MORE,
      "Other.elm": 'module Other exposing (used)\n\n\nmax : String -> String\nmax text =\n    text ++ "."\n\n\nused : String\nused =\n    max "a"\n',
      "Main.elm": main("import ListMore\nimport Other", "Html.text (String.concat (ListMore.twice Other.used))"),
    },
    call: move("max"),
    reason: /at src\/Other\.elm:11 max would also be the max that the import of Basics exposes/,
  },
  {
    name: "a moved function whose name its new module writes for Basics",
    files: {
      "ListMore.elm": LIST_MORE.replace("[ it, it ]", "List.repeat (max 1 2) it"),
      "Other.elm": dropOf("Other").replaceAll("drop", "max"),
      "Main.elm": main("import ListMore\nimport Other", 'Html.text (String.concat (ListMore.twice (Other.max "a")))'),
    },
    call: move("max"),
    reason: /at src\/ListMore\.elm:6 max names something else, which the moved function would take the place of/,
  },
];

for (const { name, files, call: request, reason } of REFUSED) {
  test(`refused: ${name}`, async (t) => {
    const context = await projectOf(t, files);
    const refused = await call(context, request);
    assert.equal(refused.isError, true, refused.text);
    assert.match(refused.text, reason);
    assert.deepEqual(texts(context.project, files), files);
  });
}

const DONE = [
  {
    name: "a name that the module of the shared alias does not expose",
    files: { "ListMore.elm": LIST_MORE, "Main.elm": main("import ListMore as List", 'Html.text (String.concat (List.drop 1 (List.twice "a")))') },
    calls: [rename("function", "twice", "double")],
    left: /List\.drop 1 \(List\.double "a"\)/,
  },
  {
    name: "a name of a default import under another alias, and one that the module keeps to itself",
    files: {
      "ListMore.elm": LIST_MORE.replace("[ it, it ]", "[ it, hidden ]") + '\n\nhidden : String\nhidden =\n    "h"\n',
      "Main.elm": main("import ListMore as List", 'Html.text (String.concat (List.drop 1 (List.twice "a")))'),
      "Side.elm": 'module Side exposing (side)\n\nimport ListMore as More\n\n\nside : List String\nside =\n    List.drop 1 (More.twice "a")\n',
    },
    calls: [rename("function", "hidden", "drop")],
    left: /List\.drop 1 \(List\.twice "a"\)/,
  },
  {
    name: "a new variant and a moved function whose names nothing else has there",
    files: { "ListMore.elm": THING, "Other.elm": dropOf("Other"), "Main.elm": main("import ListMore as Maybe\nimport Other", 'Html.text (Maybe.withDefault "" (Maybe.Just (Other.drop "a")))') },
    calls: [add("Three"), move("drop")],
    left: /Maybe\.Just \(Maybe\.drop "a"\)/,
  },
  {
    name: "a new variant with the name of a default one that no file sees beside it",
    files: { "ListMore.elm": THING, "Main.elm": main("import ListMore", "Html.text (Debug.toString ( ListMore.first, Just 1 ))") },
    calls: [add("Just")],
    left: /Just 1/,
  },
];

for (const { name, files, calls, left } of DONE) {
  test(`done: ${name}`, async (t) => {
    const context = await projectOf(t, files);
    for (const request of calls) {
      const done = await call(context, request);
      assert.equal(done.isError, false, done.text);
    }
    assert.match(texts(context.project, files)["Main.elm"], left);
    // A module that a move emptied is no part of the program any longer, once nothing imports it
    if (!files["Other.elm"]) await assertCompiles(context.client, context.project);
  });
}

test("a use that was written before its name was there does not stop the refactoring that brings it", async (t) => {
  const files = { "ListMore.elm": THING, "Main.elm": main("import ListMore as Maybe", 'Html.text (Debug.toString Maybe.first)') };
  const context = await projectOf(t, files);
  const path = join(context.project, "src/Main.elm");
  writeFileSync(path, files["Main.elm"].replace("Maybe.first", "[ Maybe.first, Maybe.Three ]"));
  const added = await call(context, add("Three"));
  assert.equal(added.isError, false, added.text);
  await assertCompiles(context.client, context.project);
});
