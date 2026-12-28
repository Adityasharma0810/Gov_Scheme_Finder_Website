import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

test("Vercel serves catalogue requests outside the project working directory", async (t) => {
  const root = process.cwd();
  t.after(() => process.chdir(root));
  process.env.VERCEL = "1";
  delete process.env.RENDER;
  delete process.env.PATRAM_BACKEND;
  delete process.env.PATRAM_URL;
  delete process.env.SARVAM_API_KEY;
  const config = JSON.parse(readFileSync("vercel.json", "utf8"));
  assert.equal(config.functions["api/schemes.js"].includeFiles, "data/**");
  assert.ok(config.rewrites.some((r) => r.source.includes("translate")));
  process.chdir(fileURLToPath(new URL("./public/", import.meta.url)));
  const { default: handler } = await import("./api/schemes.js");
  const host = "schemesetu.example";
  async function call(route, body, origin = "https://" + host) {
    let status, response;
    await handler(
      {
        url: "/api/schemes?route=" + route,
        method: body === undefined ? "GET" : "POST",
        body,
        headers: { host, origin },
      },
      {
        setHeader() {},
        writeHead(code) {
          status = code;
        },
        end(text) {
          response = JSON.parse(text);
        },
      },
    );
    return { status, response };
  }
  const info = await call("info");
  assert.equal(info.status, 200);
  assert.equal(info.response.backend, "catalogue");
  assert.ok(info.response.districts.Maharashtra.includes("Pune"));
  assert.equal(info.response.voice, false);
  assert.equal(
    (await call("translate", { text: "Benefits", target: "mr-IN" })).status,
    503,
  );
  assert.equal((await call("search", "{")).status, 400);
  const untranslated = await call("search", { q: "शेतकरी", language: "mr-IN" });
  assert.equal(untranslated.status, 422);
  assert.equal(untranslated.response.error, "translation");
  const result = await call("search", JSON.stringify({ q: "PM Kisan" }));
  assert.equal(result.response.items[0].id, 2426);
  const saved = await call("saved", { ids: [2426] });
  assert.equal(saved.response.items[0].id, 2426);
  const excerpts = await call("ask", {
    id: 2426,
    q: "Which documents do I need?",
    excerptsOnly: true,
  });
  assert.equal(excerpts.status, 200);
  assert.equal(excerpts.response.backend, "catalogue");
  assert.equal(excerpts.response.answer, undefined);
  assert.match(excerpts.response.sources[0].text, /Landholding papers/);
  const imageQuestion = { id: 2426, excerptsOnly: true, q: "Is this enough?" };
  const reviewed = await call("ask", {
    ...imageQuestion,
    documents: ["Aadhaar Card"],
  });
  assert.equal(reviewed.response.sources[0].key, "documents");
  assert.equal(reviewed.response.answer, undefined);
  for (const documents of [
    "wrong shape",
    null,
    [{}],
    [42],
    [" "],
    ["x".repeat(161)],
    ["one", "two", "three", "four"],
    ["1234 5678 9012"],
    ["५४३२१०"],
    ["ABCDF1234A"],
    ["me@example.org"],
    ["data:image/png;base64,xyz"],
  ]) {
    assert.equal(
      (await call("ask", { ...imageQuestion, documents })).status,
      400,
    );
  }
  assert.equal(
    (await call("ask", { ...imageQuestion, documents: ["आधार कार्ड"] })).status,
    422,
  );
  assert.equal((await call("search", {}, "https://other.example")).status, 403);
  assert.equal(
    (await call("ask", { id: 2426, q: "How to apply?" })).status,
    503,
  );
});
