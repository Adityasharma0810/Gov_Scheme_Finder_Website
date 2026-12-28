import test from "node:test";
import assert from "node:assert/strict";
test("Sarvam speech adapter request and response formats", async (t) => {
  process.env.SARVAM_API_KEY = "mock-key";
  const { speech } = await import("./speech.js");
  t.mock.method(globalThis, "fetch", async (url, { headers, body }) => {
    assert.equal(headers["api-subscription-key"], "mock-key");
    if (url.endsWith("/speech-to-text")) {
      assert.equal(body.get("mode"), "translate");
      assert.equal(body.get("file").type, "audio/webm");
      return Response.json({ transcript: "farmer in Pune" });
    }
    assert.ok(url.endsWith("/text-to-speech"));
    const req = JSON.parse(body);
    assert.equal(req.language_code, "en-IN");
    assert.ok(req.text.length > 0 && req.text.length <= 1200);
    return Response.json({ audios: ["mock-audio"] });
  });
  assert.equal(
    (await speech("/stt", Buffer.from("sample"), "audio/webm;codecs=opus"))
      .text,
    "farmer in Pune",
  );
  assert.equal(
    (await speech("/tts", Buffer.from('{"id":1}'), "application/json")).audio,
    "mock-audio",
  );
});

test("Typed input uses Sarvam detection or a selected language, with English bypass", async (t) => {
  process.env.SARVAM_API_KEY = "mock-key";
  const { toEnglish, translate } = await import("./speech.js");
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, { headers, body }) => {
    assert.equal(headers["api-subscription-key"], "mock-key");
    const req = JSON.parse(body);
    calls.push(req);
    if (url.endsWith("/text-lid"))
      return Response.json({ language_code: "hi-IN" });
    assert.ok(url.endsWith("/translate"));
    assert.equal(req.model, "sarvam-translate:v1");
    return Response.json({
      translated_text:
        req.target_language_code === "en-IN"
          ? "What else do I need?"
          : "कागदपत्रे",
    });
  });
  assert.equal(await toEnglish("PM-KISAN"), "PM-KISAN");
  assert.equal(await toEnglish("How do I apply?", "en-IN"), "How do I apply?");
  assert.equal(calls.length, 0);
  assert.equal(await toEnglish("और क्या चाहिए?"), "What else do I need?");
  assert.equal(calls[1].source_language_code, "hi-IN");
  assert.equal(
    await toEnglish("आणखी काय हवे?", "mr-IN"),
    "What else do I need?",
  );
  assert.equal(calls[2].source_language_code, "mr-IN");
  assert.equal(await translate("Documents", "en-IN", "mr-IN"), "कागदपत्रे");
  assert.equal(calls.length, 4);
  await assert.rejects(toEnglish("query", "invalid"));
  await assert.rejects(translate("x".repeat(2001), "en-IN", "hi-IN"));
  assert.equal(calls.length, 4);
});

test("Failed translation never returns unprocessed Indic text as English", async (t) => {
  const { toEnglish } = await import("./speech.js");
  t.mock.method(
    globalThis,
    "fetch",
    async () => new Response(null, { status: 503 }),
  );
  await assert.rejects(toEnglish("मदत हवी"));
  await assert.rejects(toEnglish("मदत हवी", "mr-IN"));
  assert.equal(await toEnglish("How can I apply?"), "How can I apply?");
});
