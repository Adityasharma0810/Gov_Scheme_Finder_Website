// Run on the computer containing the existing HQQ checkpoint. Only this
// authenticated, loopback-bound adapter should be connected to the tunnel.
import http from "node:http";
import { timingSafeEqual } from "node:crypto";
import { generate, start, status, useLocal } from "./local-patram.js";
const key = process.env.PATRAM_BRIDGE_KEY;
if (!key || key.length < 32)
  throw Error("Generate a long random PATRAM_BRIDGE_KEY first.");
if (!useLocal)
  throw Error("Install the 3-bit checkpoint and set PATRAM_BACKEND=auto.");
const expected = Buffer.from("Bearer " + key);
const server = http.createServer(async (req, res) => {
  const send = (code, body = {}) => {
    res.writeHead(code, {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    });
    res.end(JSON.stringify(body));
  };
  if (req.method !== "POST" || req.url !== "/v1/chat/completions")
    return send(404);
  const auth = Buffer.from(req.headers.authorization || "");
  if (auth.length !== expected.length || !timingSafeEqual(auth, expected))
    return send(401);
  if (status().status !== "ready") {
    start();
    return send(503);
  }
  let data;
  try {
    const chunks = [];
    let size = 0;
    for await (const b of req) {
      if ((size += b.length) > 32768) return send(413);
      chunks.push(b);
    }
    data = JSON.parse(Buffer.concat(chunks));
  } catch {
    return send(400);
  }
  const prompt = data?.messages?.[0]?.content;
  if (
    data?.model !== "bharatgenai/Patram1.5-7B" ||
    data.messages?.length !== 1 ||
    data.messages[0]?.role !== "user" ||
    typeof prompt !== "string" ||
    !prompt.trim() ||
    prompt.length > 8000 ||
    ![8, 112].includes(data.max_tokens)
  )
    return send(400);
  try {
    const { answer } = await generate(prompt, data.max_tokens);
    return send(200, {
      choices: [{ message: { role: "assistant", content: answer } }],
    });
  } catch {
    return send(503);
  }
});
server.requestTimeout = 15000;
server.listen(8000, "127.0.0.1", () => {
  console.log("Patram bridge on 127.0.0.1:8000. Loading the model…");
  start();
});
