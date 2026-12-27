import fs from "node:fs";
import { parse } from "csv-parse/sync";
import { states, location } from "./terms.js";
export const districts = Object.fromEntries(states.map((s) => [s, []]));
const byName = new Map(),
  codes = new Set();
const directory = new URL("./data/districts.08Dec2026.csv", import.meta.url);
for (const r of parse(fs.readFileSync(directory), {
  columns: true,
})) {
  const state = states.find(
    (s) =>
      s.toLowerCase() ===
      r["State Name (In English)"].replace(/^The /, "").toLowerCase(),
  );
  const name = r["District Name(In English)"].trim(),
    code = r["District Code"];
  if (!state || !name || codes.has(code))
    throw Error("Invalid district " + code);
  codes.add(code);
  districts[state].push(name);
  const key = name.toLowerCase();
  if (!byName.has(key)) byName.set(key, []);
  byName.get(key).push({ state, name });
}
if (Object.values(districts).some((a) => !a.length))
  throw Error("Missing state");
for (const [n, v] of [...byName])
  if (n.includes("(")) byName.set(n.split("(")[0].trim(), v);
const pattern = new RegExp(
  "(?<![a-z0-9])(" +
    [...byName.keys()]
      .sort((a, b) => b.length - a.length)
      .map((x) => x.replace(/[.*+?^$()|[\]{}\\]/g, "\\$&"))
      .join("|") +
    ")(?![a-z0-9])",
  "gi",
);
export function mentions(text) {
  return [
    ...new Set(
      text
        .toLowerCase()
        .replace(
          /\b(bangalore|bengaluru)\b(?! rural| south| urban)/g,
          "bengaluru urban",
        )
        .match(pattern) || [],
    ),
  ]
    .filter(
      (n) =>
        ![
          "west",
          "east",
          "south",
          "north",
          "central",
          "lower",
          "upper",
        ].includes(n),
    )
    .flatMap((n) => byName.get(n));
}
export function route(q, region, district) {
  if (district && !districts[region]?.includes(district))
    throw Error("Invalid district");
  region ||= location(q);
  const choices = (
    region === "Delhi" && byName.has(q.toLowerCase())
      ? byName.get(q.toLowerCase())
      : mentions(q)
  ).filter((d) => !region || d.state === region);
  const options = [...new Set(choices.map((d) => d.state))];
  if (options.length > 1) return { options };
  return {
    region: region || options[0],
    district: district || (choices.length === 1 ? choices[0].name : ""),
  };
}
