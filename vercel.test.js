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
  const config = JSON.parse(readFileSync("vercel.json", "utf8"));
  assert.equal(config.functions["api/schemes.js"].includeFiles, "data/**");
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
  const result = await call("search", JSON.stringify({ q: "PM Kisan" }));
  assert.equal(result.response.items[0].id, 2426);
  const saved = await call("saved", { ids: [2426] });
  assert.equal(saved.response.items[0].id, 2426);
  assert.equal((await call("search", {}, "https://other.example")).status, 403);
  assert.equal(
    (await call("ask", { id: 2426, q: "How to apply?" })).status,
    503,
  );
});
