// Capture exactly the inputs the site prepares for each question, without
// starting the model. The returned jobs contain no reference answers.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { rows } from "../search.js";
import { ask } from "../scheme-assistant.js";

const { answers } = JSON.parse(
  readFileSync(new URL("scheme-checks.json", import.meta.url), "utf8"),
);
const prompts = [];
for (const { id, scheme, question } of answers) {
  const row = rows[id];
  assert.equal(row.scheme_name, scheme);
  await ask(row, question, [], async (prompt, limit) => {
    const start = prompt.indexOf("\n" + scheme + "\n");
    const end = prompt.lastIndexOf("\nQuestion: ");
    assert.ok(start > 0 && end > start);
    prompts.push({
      id,
      prefix: prompt.slice(0, start + 1),
      document: prompt.slice(start + 1, end),
      suffix: prompt.slice(end),
      limit,
    });
    return { answer: "" };
  });
}
process.stdout.write(JSON.stringify(prompts));
