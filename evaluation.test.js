import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { ask } from "./scheme-assistant.js";
import { rows } from "./search.js";

// This checks the display logic on stored outputs. No inference or network calls.
test("SchemeSetu formats 30 captured scheme answers using the original scoring rules", async () => {
  const fixture = JSON.parse(
    readFileSync(
      new URL("./evaluation/scheme-checks.json", import.meta.url),
      "utf8",
    ),
  );
  assert.equal(new Set(fixture.answers.map((item) => item.id)).size, 30);
  let raw = 0;
  let matched = 0;
  for (const item of fixture.answers) {
    const { id, question, model, displayed, pattern } = item;
    const rule = new RegExp(pattern, "is");
    assert.equal(rule.test(model), item.rawMatch);
    const result = await ask(rows[id], question, [], async () => ({
      answer: model,
    }));
    assert.equal(result.answer, displayed, "record " + id);
    assert.equal(rule.test(result.answer), item.match);
    raw += Number(rule.test(model));
    matched += Number(rule.test(result.answer));
  }
  assert.equal(raw, 29);
  assert.equal(matched, fixture.matched);
  assert.equal(matched, fixture.total);
});
