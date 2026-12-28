import test from "node:test";
import assert from "node:assert/strict";
import {
  ask,
  evidence,
  rankLocal,
  preserveAmountUnit,
} from "./scheme-assistant.js";
import { g, rows, shortlist } from "./search.js";

test("Exact scheme name and common PM-KISAN alias reach the same record", () => {
  for (const q of [
    "Pradhan Mantri Kisan Samman Nidhi",
    "PM-KISAN",
    "PM Kisan",
    "PMKISAN",
    "PM Kisan Yojana",
    "PM Kisan scheme",
    "How can I get income support from the PM Kisan Yojana?",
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
test("Unverified acronym expansions and invented offices do not become directions", async () => {
  for (const answer of [
    "Go to VLE (Village Level Enrolment)",
    "Visit the VLE office",
  ]) {
    const reply = await ask(rows[2426], "Where can I apply?", [], async () => ({
      answer,
    }));
    assert.match(reply.answer, /could not verify/);
    assert.doesNotMatch(reply.answer, /Enrolment|VLE office/);
    assert.equal(reply.sources[0].key, "application");
  }
});
test("Benefits preserve a requested and unambiguous unit only for a bare amount", () => {
  const check = (source, question = "How many crore?", answer = "2.00") =>
    preserveAmountUnit(answer, question, [{ key: "benefits", text: source }]);
  assert.equal(check("Maximum Rs 2 Cr."), "2.00 crore");
  assert.equal(check("₹2 lakhs", "How many lakh?"), "2.00 lakh");
  for (const ambiguous of [
    "₹12 crore",
    "₹1.2 crore",
    "2 lakh",
    "2 lakh or 2 crore",
    "2%",
  ]) {
    assert.equal(check(ambiguous), "2.00");
  }
  assert.equal(check("2 crore", "What is the cap?"), "2.00");
  assert.equal(check("2 crore", "How many crore?", "₹2 crore"), "₹2 crore");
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
