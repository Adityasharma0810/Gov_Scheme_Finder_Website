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
