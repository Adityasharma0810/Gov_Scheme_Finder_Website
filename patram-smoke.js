import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({
  viewport: { width: 1360, height: 940 },
  deviceScaleFactor: 0.85,
});
page.on("pageerror", console.error);
page.setDefaultTimeout(160000);
try {
  await page.goto("http://127.0.0.1:3101", { waitUntil: "networkidle" });
  await page.fill("#hero textarea", "PM-KISAN");
  const rankResult = page.waitForResponse("**/search");
  await page.click("#submit");
  const ranked = await (await rankResult).json();
  console.log(ranked.mode, ranked.items[0].id, ranked.items[0].scheme_name);
  assert.match(ranked.mode, /Patram 1.5/);
  assert.equal(ranked.items[0].id, 2426);
  await page.locator("[data-open]").first().click();
  await page.fill(
    "#askQuestion",
    "I have Aadhaar and a savings bank account. Which other document do I need? Name only the missing item.",
  );
  const first = page.waitForResponse("**/ask");
  await page.click('#askForm button[type="submit"]');
  const data = await (await first).json();
  console.log(data.mode, data.seconds, data.answer, data.peakMiB);
  await page.waitForSelector(".conversation summary");
  await page.screenshot({ path: "patram-chat.png" });
  assert.match(data.answer, /land/i);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "patram-mobile.png" });
  assert.equal(
    await page.evaluate(
      () =>
        document.querySelector("dialog").scrollWidth <=
        document.querySelector("dialog").clientWidth,
    ),
    true,
  );
  await page.click("#close");
  await page.click("#more");
  await page.click('[data-cat="0"]');
  await page.locator("[data-open]").first().click();
  assert.equal(await page.locator(".question").count(), 0);
  assert.equal(await page.locator("#askForm").count(), 1);
  console.log("Manual scheme panel passed");
} finally {
  await browser.close();
}
