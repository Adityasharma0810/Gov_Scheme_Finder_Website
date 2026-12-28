// Offline browser check with a printed sample, the real OCR worker and catalogue mode.
import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { once } from "node:events";
import http from "node:http";

process.env.PATRAM_BACKEND = "remote";
delete process.env.SARVAM_API_KEY;
delete process.env.RENDER;
delete process.env.VERCEL;
const server = http.createServer().listen(0, "127.0.0.1");
await once(server, "listening");
process.env.PORT = String(server.address().port);
const { handleRequest } = await import("./request-handler.js");
server.on("request", handleRequest);
let browser;
try {
  browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage({
    viewport: { width: 375, height: 812 },
    deviceScaleFactor: 2,
  });
  await page.setContent(
    '<main style="background:white;padding:25px;font:26px Arial">Aadhaar Card</main>',
  );
  const buffer = await page.locator("main").screenshot();
  const file = { name: "private-sample.png", mimeType: "image/png", buffer };
  const sent = [];
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (req) => {
    if (req.method() === "POST")
      sent.push([new URL(req.url()).pathname, req.postData()]);
  });
  await page.addInitScript(() => (localStorage.schemes = "[2426]"));
  await page.goto("http://127.0.0.1:" + process.env.PORT);
  await page.click("#saved");
  const open = page.locator("[data-open]").first();
  await open.click();
  const pick = page.locator("#docPicker");
  const attach = page.locator("#attachImages");
  const send = page.locator('#askForm button[type="submit"]');
  const reviewed = page.locator("#docConfirmed");
  const field = page.locator(".doc-row textarea");
  const status = page.locator("#docStatus");
  const choose = page.waitForEvent("filechooser");
  await attach.click();
  await (
    await choose
  ).setFiles({ ...file, name: "bad.pdf", mimeType: "application/pdf" });
  assert.match(await status.innerText(), /JPG/);
  await pick.setInputFiles([file, file, file, file]);
  assert.equal(await field.count(), 0);
  await pick.setInputFiles([file, file]);
  await page.waitForSelector("#docConfirmed:enabled");
  assert.equal(await field.count(), 2);
  assert.match(await field.first().inputValue(), /Aadhaar Card/i);
  await page.locator(".doc-row button").last().click();
  assert.equal(await field.count(), 1);
  assert.equal(
    await page
      .locator("dialog")
      .evaluate((el) => el.scrollWidth <= el.clientWidth),
    true,
  );
  await send.click();
  assert.match(await status.innerText(), /tick the box/);
  await reviewed.check();
  await field.fill("1234 5678 9012");
  assert.equal(await reviewed.isChecked(), false);
  await send.click();
  assert.equal(await field.getAttribute("aria-invalid"), "true");
  assert.deepEqual(
    sent.map(([path]) => path),
    ["/saved"],
  );
  await field.fill("Aadhaar Card and savings account");
  assert.ok(await field.evaluate((el) => el.scrollHeight <= el.clientHeight));
  await reviewed.check();
  await send.click();
  await page.waitForSelector(".conversation summary");
  assert.deepEqual(
    sent.map(([path]) => path),
    ["/saved", "/ask"],
  );
  assert.ok(!sent[1][1].includes(file.name));
  const body = JSON.parse(sent[1][1]);
  assert.deepEqual(body.documents, ["Aadhaar Card and savings account"]);
  assert.equal(body.q, "What documents am I still missing?");
  assert.match(await page.locator(".reply").innerText(), /Landholding papers/);
  assert.equal(await field.count(), 0);
  await pick.setInputFiles(file);
  await page.click("#close");
  await open.click();
  assert.equal(await field.count(), 0);
  assert.equal(await page.locator(".question").count(), 0);
  assert.deepEqual(errors, []);
  console.log(
    "Mobile attachment, OCR, review, removal, source lookup and cleanup passed.",
  );
} finally {
  await browser?.close();
  server.close();
}
