import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import test from "node:test";

test("Render accepts only the configured site and uses the HF handler for search and Q&A", async (t) => {
  const origin = "https://schemesetu.example";
  const host = "schemesetu.onrender.com";
  const endpoint = "https://inference.example";
  Object.assign(process.env, {
    RENDER: "true",
    RENDER_EXTERNAL_HOSTNAME: host,
    FRONTEND_ORIGIN: origin,
    PATRAM_BACKEND: "hf",
    PATRAM_URL: endpoint,
    PATRAM_KEY: "test-key",
    SARVAM_API_KEY: "test-speech-key",
    PORT: "0",
  });
  const calls = [];
  const translationCalls = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url === "https://api.sarvam.ai/text-lid") {
      assert.equal(JSON.parse(options.body).input, "आधार कार्ड");
      return Response.json({ language_code: "hi-IN" });
    }
    if (url === "https://api.sarvam.ai/translate") {
      assert.equal(options.headers["api-subscription-key"], "test-speech-key");
      const req = JSON.parse(options.body);
      translationCalls.push(req);
      return Response.json({
        translated_text: {
          "पीएम किसान": "PM Kisan",
          "कोणती कागदपत्रे हवीत?": "What documents do I need?",
          "Landholding papers": "जमिनीची कागदपत्रे",
          "आधार कार्ड": "Aadhaar Card",
        }[req.input],
      });
    }
    assert.equal(url, endpoint);
    assert.equal(options.headers.Authorization, "Bearer test-key");
    const body = JSON.parse(options.body);
    calls.push(body);
    return Response.json({
      generated_text: calls.length === 1 ? "1" : "Landholding papers",
    });
  });
  const { server } = await import("./server.js");
  t.after(() => server.close());
  if (!server.listening) await once(server, "listening");
  function request(path, method = "GET", data, from = origin) {
    return new Promise((resolve, reject) => {
      const req = http.request(
        {
          hostname: "127.0.0.1",
          port: server.address().port,
          path,
          method,
          headers: { host, origin: from, "sec-fetch-site": "cross-site" },
        },
        (response) => {
          let body = "";
          response.on("data", (chunk) => {
            body += chunk;
          });
          response.on("end", () =>
            resolve({
              code: response.statusCode,
              headers: response.headers,
              body: body && JSON.parse(body),
            }),
          );
        },
      );
      req.on("error", reject);
      req.end(data && JSON.stringify(data));
    });
  }
  assert.equal((await request("/healthz")).code, 200);
  assert.equal(
    (await request("/search", "POST", { q: "test" }, "https://other.example"))
      .code,
    403,
  );
  const preflight = await request("/stt", "OPTIONS");
  assert.equal(preflight.code, 204);
  assert.equal(preflight.headers["access-control-allow-origin"], origin);
  const { body: info } = await request("/info");
  assert.equal(info.chat, true);
  assert.equal(info.backend, "hf");
  assert.equal(info.local, false);
  assert.ok(!JSON.stringify(info).includes("test-key"));
  assert.ok(!JSON.stringify(info).includes("test-speech-key"));
  const { body: result } = await request("/search", "POST", {
    q: "पीएम किसान",
    language: "hi-IN",
    region: "Maharashtra",
    district: "Pune",
  });
  assert.equal(result.englishQuery, "PM Kisan");
  assert.match(calls[0].inputs, /PM Kisan Maharashtra Pune/);
  assert.equal(result.items[0].id, 2426);
  assert.equal(result.backend, "hf");
  assert.equal(result.mode, "Patram 1.5 · 3-bit");
  const { body: reply } = await request("/ask", "POST", {
    id: 2426,
    q: "कोणती कागदपत्रे हवीत?",
    language: "mr-IN",
  });
  assert.equal(reply.englishQuery, "What documents do I need?");
  assert.match(calls[1].inputs, /Question: What documents do I need/);
  assert.doesNotMatch(calls[1].inputs, /कोणती/);
  assert.equal(reply.answer, "Landholding papers");
  assert.equal(reply.backend, "hf");
  assert.equal(reply.sources[0].key, "documents");
  assert.match(calls[1].inputs, /Landholding papers/);
  assert.deepEqual(
    calls.map((c) => c.parameters.max_new_tokens),
    [8, 112],
  );
  const view = await request("/translate", "POST", {
    text: reply.answer,
    target: "mr-IN",
  });
  assert.equal(view.body.text, "जमिनीची कागदपत्रे");
  assert.deepEqual(
    translationCalls.map((r) => [
      r.source_language_code,
      r.target_language_code,
    ]),
    [
      ["hi-IN", "en-IN"],
      ["mr-IN", "en-IN"],
      ["en-IN", "mr-IN"],
    ],
  );
  assert.equal(
    (await request("/search", "POST", { q: "help", language: "xx" })).code,
    400,
  );
  assert.equal(
    (await request("/ask", "POST", { id: 2426, q: "?", language: "mr-IN" }))
      .code,
    422,
  );
  assert.equal(calls.length, 2);
  const photo = await request("/ask", "POST", {
    id: 2426,
    q: "What else do I need?",
    language: "en-IN",
    documents: ["आधार कार्ड", "Savings Bank Account"],
  });
  assert.equal(photo.code, 200);
  assert.match(
    calls[2].inputs,
    /I have: \["Aadhaar Card","Savings Bank Account"\]/,
  );
  assert.match(calls[2].inputs, /Name only the missing items/);
  assert.doesNotMatch(calls[2].inputs, /आधार/);
  assert.equal(photo.body.sources[0].key, "documents");
  assert.equal(photo.body.documents, undefined);
});

test("Chat mode works with the authenticated local bridge", async (t) => {
  process.env.PATRAM_BACKEND = "chat";
  process.env.PATRAM_URL = "https://bridge.example/v1/chat/completions";
  process.env.PATRAM_KEY = "bridge-test";
  const { remoteGenerate } = await import("./patram-chat.mjs?bridge");
  t.mock.method(globalThis, "fetch", async (url, { headers, body }) => {
    assert.equal(url, process.env.PATRAM_URL);
    assert.equal(headers.Authorization, "Bearer bridge-test");
    assert.deepEqual(JSON.parse(body).messages, [
      { role: "user", content: "question" },
    ]);
    return Response.json({ choices: [{ message: { content: "answer" } }] });
  });
  assert.equal((await remoteGenerate("question", 112)).answer, "answer");
});
