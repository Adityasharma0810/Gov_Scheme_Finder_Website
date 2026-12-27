import test from "node:test";
import assert from "node:assert/strict";
import { route, districts } from "./geo.js";
import { g, rows, shortlist, rerank } from "./search.js";
test("Every source record maps to a reachable node", () => {
  const nodes = Object.values(g.nodes);
  assert.equal(nodes.length, 3397);
  assert.equal(rows.length, 3400);
  assert.equal(new Set(nodes.flatMap((n) => n.rows)).size, rows.length);
  for (const n of nodes)
    for (const id of n.rows) assert.deepEqual(rows[id], rows[n.rows[0]]);
  assert.equal(
    new Set(Object.keys(g.categories).flatMap((c) => shortlist("", "", c)))
      .size,
    nodes.length,
  );
});
test("District routing and state disambiguation", () => {
  assert.equal(Object.keys(districts).length, 36);
  assert.equal(Object.values(districts).flat().length, 790);
  for (const [state, names] of Object.entries(districts))
    for (const name of names) {
      assert.equal(route("", state, name).district, name);
      if (["East", "West", "South", "North", "Central"].includes(name))
        continue;
      const r = route(name);
      if (r.options) assert.ok(r.options.includes(state));
      else assert.equal(r.region, state, name);
    }
  assert.throws(() => route("", "Punjab", "Pune"));
  assert.equal(route("loans for farmers in Pune").region, "Maharashtra");
  assert.equal(route("Bilaspur").options.length, 2);
  assert.equal(route("Bilaspur", "Chhattisgarh").district, "Bilaspur");
});
test("Local, state and national matches stay inside selected branches", () => {
  const ids = shortlist("farmer irrigation", "Maharashtra", "", "Pune");
  assert.match(rows[ids[0]].scheme_name, /irrigation/i);
  assert.ok(
    ids.every((id) => ["Central", "Maharashtra"].includes(g.nodes[id].region)),
  );
  assert.ok(ids.some((id) => g.nodes[id].region === "Central"));
  assert.deepEqual(shortlist("qzxxyzz"), []);
});
test("Patram receives a document and can only return retrieved IDs", async (t) => {
  let answer = "[4,2]";
  t.mock.method(globalThis, "fetch", async (url, opts) => {
    const req = JSON.parse(opts.body);
    assert.match(req.messages[0].content[0].image_url.url, /^data:image\/png/);
    return Response.json({ choices: [{ message: { content: answer } }] });
  });
  assert.deepEqual(await rerank([2, 4], "test"), [4, 2]);
  answer = "[999]";
  await assert.rejects(rerank([2, 4], "test"));
});
