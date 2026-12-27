import fs from "node:fs";
import { parse } from "csv-parse/sync";
import { words, location } from "./terms.js";
import { mentions, districts } from "./geo.js";
const rows = parse(fs.readFileSync("gov_scheme_data.csv"), {
  bom: true,
  columns: (h) => h.map((k) => k || "unnamed"),
});
const graph = {
  districts,
  local: {},
  levels: {},
  regions: {},
  categories: {},
  tags: Object.create(null),
  terms: Object.create(null),
  nodes: {},
};
const seen = new Map();
function link(group, key, id) {
  (graph[group][key] ??= []).push(id);
}
for (const [id, r] of rows.entries()) {
  const k = JSON.stringify(r);
  if (seen.has(k)) {
    graph.nodes[seen.get(k)].rows.push(id);
    continue;
  }
  seen.set(k, id);
  const places = mentions([r.scheme_name, r.eligibility, r.details].join(" "));
  const inferred = new Set(places.map((x) => x.state));
  const region =
    r.level === "Central"
      ? "Central"
      : location([r.scheme_name, r.eligibility, r.details].join(" ")) ||
        (inferred.size === 1 ? [...inferred][0] : "Unspecified");
  for (const place of places)
    if (region === place.state || region === "Central")
      link("local", place.state + "|" + place.name, id);
  const categories = r.schemeCategory
    .split(/, (?!IT & Communications)/)
    .map((c) => c.replace(/,(?! )/g, ", "));
  graph.nodes[id] = { rows: [id], region, categories };
  link("levels", r.level, id);
  link("regions", region, id);
  for (const c of categories) link("categories", c, id);
  for (const t of new Set(
    r.tags
      .split(",")
      .map((x) => x.trim().toLowerCase())
      .filter(Boolean),
  ))
    link("tags", t, id);
  const weights = new Map();
  for (const [s, w] of [
    [r.scheme_name, 9],
    [r.tags, 8],
    [r.eligibility, 4],
    [r.details, 3],
    [r.benefits, 2],
    [r.schemeCategory, 1],
  ]) {
    for (const word of new Set(words(s)))
      weights.set(word, (weights.get(word) || 0) + w);
  }
  for (const [word, w] of weights) (graph.terms[word] ??= []).push([id, w]);
}
for (const [name, obj] of Object.entries({ schemes: rows, graph }))
  fs.writeFileSync("data/" + name + ".json", JSON.stringify(obj));
console.log(
  rows.length,
  seen.size,
  Object.keys(graph.terms).length,
  Object.keys(graph.categories),
);
