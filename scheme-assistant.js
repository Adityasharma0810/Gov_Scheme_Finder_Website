import { words } from "./terms.js";
import { generate } from "./local-patram.js";

const fields = [
  [
    "documents",
    "Documents",
    /document|papers?|proof|certificate|aadhaa?r|pan card|what else|missing|bring|id card/i,
  ],
  [
    "application",
    "How to apply",
    /apply|application|register|office|where|online|portal|submit|steps|website|deadline|last date/i,
  ],
  [
    "eligibility",
    "Eligibility",
    /eligib|qualif|^can i|\bage\b|old|income|reside|lived|category|who|years|criteria/i,
  ],
  [
    "benefits",
    "Benefits",
    /amount|benefit|money|paid|financial|subsidy|installment|how much|rate|payment/i,
  ],
  ["details", "Overview", /purpose|about|overview|what is|explain|department/i],
];

function excerpt(value, terms, limit) {
  const s = value.replace(/\s+/g, " ").trim();
  if (s.length <= limit) return s;
  // Keep the introductory instructions and, when possible, the part the user mentions.
  const matches = [...s.matchAll(/[^.!?]{1,240}[.!?]?/g)];
  const score = (m) => new Set(words(m[0]).filter((w) => terms.has(w))).size;
  matches.sort((a, b) => score(b) - score(a));
  const target = matches[0];
  if (!target || score(target) < 1 || target.index + target[0].length <= limit)
    return s.slice(0, limit) + "…";
  const first = Math.floor(limit * 0.38);
  const offset = Math.max(
    first,
    Math.min(s.length - limit + first, target.index),
  );
  return (
    s.slice(0, first) +
    " … " +
    s.slice(offset, offset + limit - first) +
    (offset + limit - first < s.length ? "…" : "")
  );
}

export function evidence(row, q, history) {
  const previous = history.map((h) => h.question).join(" ");
  const terms = new Set(words(q + " " + previous));
  const sections = fields
    .filter(([k]) => row[k]?.trim())
    .map(([key, title, pattern]) => {
      const match = new Set(words(row[key]).filter((w) => terms.has(w))).size;
      return {
        key,
        title,
        score:
          20 * Number(pattern.test(q)) +
          6 * Number(pattern.test(previous)) +
          Math.min(match, 5),
      };
    })
    .sort((a, b) => b.score - a.score);
  if (!sections.some((s) => s.score >= 6))
    sections.sort(
      (a, b) => Number(b.key === "details") - Number(a.key === "details"),
    );
  const targeted = sections[0]?.score >= 20;
  // Keep context focused on the current question. A single clear intent
  // needs one section, plus other directly requested sections.
  const selected = targeted ? sections.filter((s) => s.score >= 20) : sections;
  return selected.slice(0, 3).map(({ key, title }, i) => ({
    key,
    title,
    text: excerpt(row[key], terms, [920, 520, 300][i]),
  }));
}

export async function ask(row, q, history = [], infer = generate) {
  const sources = evidence(row, q, history);
  const context = sources.map((s) => s.title + ": " + s.text).join("\n");
  const previous = history
    .slice(-2)
    .map(
      (h) =>
        "Q: " + h.question.slice(0, 180) + "\nA: " + h.answer.slice(0, 180),
    )
    .join("\n");
  const focus = sources[0]?.key;
  // For additive follow-ups put the listed possessions in the same question.
  // Only resolve a pronoun to a single short phrase found in the record.
  if (
    focus === "documents" &&
    history.length &&
    /\b(?:also have|have (?:that|it|those|them) too|have that as well)\b/i.test(
      q,
    )
  ) {
    const last = history.at(-1);
    const priorItem = last.answer
      .replace(/^missing items?:\s*/i, "")
      .replace(/[.]+$/, "")
      .trim();
    const reference = /\bhave (?:that|it|those|them)(?: too| as well)?\b/i;
    const exact =
      priorItem.length > 0 &&
      priorItem.length < 90 &&
      !/[,;\n]/.test(priorItem) &&
      context.toLowerCase().includes(priorItem.toLowerCase());
    if (!reference.test(q) || exact) {
      const first = last.question.split(/[.?]/, 1)[0].slice(0, 160);
      const addition = reference.test(q)
        ? "I also have " + priorItem
        : q.split(/[.?]/, 1)[0];
      q =
        first +
        ". " +
        addition +
        ". Have I covered every listed item? If all are present say no other items are listed.";
    }
  }
  let instruction = "";
  if (/deadline|last date|closing date|due date/i.test(q))
    instruction = "If no deadline appears, answer NOT STATED.";
  else if (
    focus === "documents" &&
    /i have|already|else|missing|i hold/i.test(q)
  )
    instruction =
      "Compare what I have to the listed documents. Name only the missing items.";
  else if (focus === "application" && /where|office|portal|website/i.test(q))
    instruction =
      "Give the office, person or portal to approach as listed in the application steps.";
  else if (
    focus === "eligibility" &&
    /years|lived|residence|age|income|enough/i.test(q)
  )
    instruction =
      "Compare my situation with the specific rule in the document. Give the threshold. Do not certify eligibility.";
  const text = [
    "Answer briefly using only this document. Do not infer missing facts.",
    previous ? "Previous conversation:\n" + previous : "",
    row.scheme_name.slice(0, 220),
    context,
    "Question: " + q + " " + instruction,
  ]
    .filter(Boolean)
    .join("\n");
  const result = await infer(text, 112);
  // Avoid introducing unsupported destinations or contact details in generated advice.
  const links = result.answer.match(/(?:https?:\/\/|www\.)[^\s)]+/gi) || [];
  if (links.some((link) => !context.includes(link.replace(/[.,;]+$/, ""))))
    throw Error("Unverified link");
  return { ...result, sources, mode: "Patram 1.5 · 3-bit" };
}

export async function rankLocal(ids, q, rows, nodes, infer = generate) {
  const candidates = ids.slice(0, 6);
  const records = candidates.map((id, i) => {
    const r = rows[id];
    return (
      i +
      1 +
      ". " +
      nodes[id].region +
      " | " +
      r.scheme_name.slice(0, 130) +
      " (" +
      r.slug.slice(0, 30) +
      ")" +
      " | " +
      r.tags.slice(0, 65) +
      " | " +
      r.eligibility.slice(0, 92)
    );
  });
  const prompt =
    "Read the numbered government scheme records. Pick the best match for the applicant. Prioritize their specific need and eligibility. Return only one option number from 1 to " +
    records.length +
    ".\n" +
    records.join("\n") +
    "\nApplicant: " +
    q +
    "\nBest option number:";
  const { answer } = await infer(prompt, 8);
  const match = answer.match(/^(?:option\s*)?\[?([1-6])(?:\]|[.)\s,:-]|$)/i);
  const best = match && candidates[Number(match[1]) - 1];
  if (!Number.isInteger(best))
    throw Error("Patram did not choose a listed option");
  return [best, ...candidates.filter((id) => id !== best)].slice(0, 5);
}
