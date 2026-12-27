import { chromium } from "playwright-core";
const browser = await chromium.launch({ channel: "chrome", headless: true });
const p = await browser.newPage({
  viewport: { width: 1440, height: 940 },
  deviceScaleFactor: 0.6,
});
p.on("pageerror", console.error);
p.on("response", (r) => {
  if (!r.ok()) console.log(r.url());
});
await p.goto("http://127.0.0.1:3101", { waitUntil: "networkidle" });
await p.screenshot({ path: "screen.png" });
p.setDefaultTimeout(120000);
await p.selectOption("#state", "Maharashtra");
await p.selectOption("#district", "Pune");
await p.fill("textarea", "farmer needing irrigation");
await p.click("#submit");
await p.waitForSelector(".result");
console.log(await p.innerText("#message"));
await p.locator("[data-open]").first().click();
await p.click("article [data-save]");
await p.click("#close");
await p.click("#saved");
await p.waitForSelector(".result");
await p.click("#more");
await p.selectOption("#state", "");
await p.click('[data-cat="2"]');
await p.click(".pages button:last-child");
await p.waitForSelector(".pages");
console.log(await p.innerText(".pages"));
await p.reload({ waitUntil: "networkidle" });
await p.setViewportSize({ width: 390, height: 844 });
await p.screenshot({ path: "mobile.png" });
console.log(
  await p.evaluate(() => [
    document.body.scrollWidth,
    document.querySelector("#count").innerText,
  ]),
);
await browser.close();
