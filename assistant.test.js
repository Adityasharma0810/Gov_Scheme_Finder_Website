import test from "node:test";
import assert from "node:assert/strict";
import { ask, evidence, rankLocal } from "./scheme-assistant.js";
import { g, rows, shortlist } from "./search.js";

test("Exact scheme name and common PM-KISAN alias reach the same record", () => {
  for (const q of [
    "Pradhan Mantri Kisan Samman Nidhi",
    "PM-KISAN",
    "PM Kisan",
    "PMKISAN",
  ])
    assert.equal(shortlist(q)[0], 2426);
});

test("Ask only sends the chosen scheme and the latest two turns", async () => {
  const history = ["private text to discard", "My question", "And how?"].map(
    (question) => ({ question, answer: "Earlier answer" }),
  );
  const r = await ask(
    rows[2426],
    "What documents am I missing?",
    history,
    async (text) => {
      assert.match(text, /Landholding papers/);
      assert.match(text, /My question/);
      assert.doesNotMatch(text, /private text to discard|Delhi Pension/);
      return { answer: "Landholding papers" };
    },
  );
  assert.equal(r.sources[0].key, "documents");
  assert.equal(r.mode, "Patram 1.5 · 3-bit");
});

test("Source excerpts include application steps and residence requirements", () => {
  assert.match(
    evidence(rows[681], "Where can I apply?", [])[0].text,
    /edistrict.delhigovt.nic.in/,
  );
  assert.match(
    evidence(rows[681], "Do I meet the residence rule?", [])[0].text,
    /5 years/,
  );
});
test("Answer rejects an unsupported application link", async () => {
  await assert.rejects(
    ask(rows[681], "where?", [], async () => ({
      answer: "Go to https://invented.example.com",
    })),
    /Unverified/,
  );
});
test("Model selection is constrained to candidates and never duplicates a result", async () => {
  const ids = [681, 2426, 10];
  const ranked = await rankLocal(ids, "farmer", rows, g.nodes, async () => ({
    answer: "2",
  }));
  assert.deepEqual(ranked, [2426, 681, 10]);
  await assert.rejects(
    rankLocal(ids, "test", rows, g.nodes, async () => ({ answer: "4" })),
  );
});
