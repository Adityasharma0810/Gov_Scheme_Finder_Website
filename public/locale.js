import { languages, english, supported } from "./languages.js";
import { labels } from "./labels.js";

const $ = (selector) => document.querySelector(selector);
const selector = $("#language");
const origin = document.querySelector('meta[name="api-origin"]')?.content || "";
export let locale = english;
const packs = new Map(Object.entries(labels));
const cache = new Map();
export const t = (key) => packs.get(locale)?.[key] || key;

export function inputOptions(element, enabled) {
  if (enabled) element.add(new Option(t("Auto-detect"), "auto"));
  for (const [code, name] of Object.entries(languages)) {
    if (enabled || code === english) element.add(new Option(name, code));
  }
  element.title = element.ariaLabel = t("Input language");
  element.disabled = !enabled;
}

// Only interface labels and public catalogue text enter the cache.
async function translated(text, target) {
  const response = await fetch(origin + "/translate", {
    method: "POST",
    body: JSON.stringify({ text, target }),
  });
  if (!response.ok) throw Error("Translation unavailable");
  const result = await response.json();
  if (!result.text?.trim()) throw Error("Empty translation");
  return result.text;
}
async function batches(strings, target, current = () => true) {
  const result = [];
  for (let i = 0; i < strings.length;) {
    if (!current()) return [];
    const lines = [];
    let length = 0;
    while (
      i < strings.length &&
      lines.length < 24 &&
      length + strings[i].length + 1 <= 1900
    ) {
      const value = strings[i++].replace(/\s+/g, " ").trim();
      lines.push(value);
      length += value.length + 1;
    }
    if (!lines.length) throw Error("Long translation");
    const answer = await translated(lines.join("\n"), target);
    const parts = answer.split(/\n+/).map((item) => item.trim());
    // Never shift translations to a different scheme or control.
    if (parts.length !== lines.length || parts.some((item) => !item)) {
      if (lines.length === 1) result.push(answer);
      else {
        const mid = Math.ceil(lines.length / 2);
        result.push(
          ...(await batches(lines.slice(0, mid), target, current)),
          ...(await batches(lines.slice(mid), target, current)),
        );
      }
    } else result.push(...parts);
  }
  return result;
}
export async function localText(text, target = locale) {
  if (target === english || !text?.trim()) return text;
  let remaining = text.trim();
  const parts = [];
  while (remaining) {
    let end = Math.min(remaining.length, 1800);
    if (end < remaining.length) {
      const cut = remaining.lastIndexOf(" ", end);
      if (cut > 900) end = cut;
    }
    parts.push(await translated(remaining.slice(0, end), target));
    remaining = remaining.slice(end).trim();
  }
  return parts.join(" ");
}

export async function localizeResults(grid) {
  const target = locale;
  if (target === english) return;
  const nodes = Array.from(grid.querySelectorAll(".result h3, .result p"));
  const originals = nodes.map((n) =>
    n.textContent.trim().slice(0, n.tagName === "P" ? 250 : 350),
  );
  const keys = originals.map((str) => target + "|" + str);
  const missing = [
    ...new Set(originals.filter((s, i) => s && !cache.has(keys[i]))),
  ];
  const current = () => target === locale && nodes[0]?.isConnected;
  const translations = await batches(missing, target, current);
  if (!current()) return;
  missing.forEach((s, i) => {
    if (cache.size >= 600) cache.delete(cache.keys().next().value);
    cache.set(target + "|" + s, translations[i]);
  });
  if (target !== locale) return;
  nodes.forEach((node, i) => {
    if (!node.isConnected || !cache.has(keys[i])) return;
    node.title = node.textContent;
    node.textContent =
      cache.get(keys[i]) + (node.title.length > originals[i].length ? "…" : "");
  });
}
async function getLabels(target) {
  if (target === english || packs.has(target)) return;
  const keys = Object.keys(labels["hi-IN"]);
  const id = "schemeLabels:" + target;
  // Reuse public interface labels across refreshes. Never persist questions or answers.
  try {
    const saved = JSON.parse(sessionStorage.getItem(id));
    if (
      saved &&
      keys.every((key) => typeof saved[key] === "string" && saved[key].trim())
    ) {
      packs.set(target, saved);
      return;
    }
  } catch {
    // Storage can be unavailable in a restricted browser.
  }
  const values = await batches(keys, target);
  packs.set(target, Object.fromEntries(keys.map((key, i) => [key, values[i]])));
  try {
    sessionStorage.setItem(id, JSON.stringify(packs.get(target)));
  } catch {
    // The in-memory pack still works.
  }
}
const originals = new WeakMap();
function applyStatic() {
  for (const el of document.querySelectorAll(
    "header button, #hero > p, .eyebrow, #submit, #ideas, #ideas button, footer, #privacyLine, #state option:first-child, #district option:first-child",
  )) {
    for (const node of el.childNodes) {
      if (node.nodeType !== Node.TEXT_NODE || !node.data.trim()) continue;
      if (!originals.has(node))
        originals.set(node, node.data.trim().replace(/\s+/g, " "));
      const key = originals.get(node);
      node.data = t(
        key === "GOVERNMENT SCHEME FINDER" ? "Government scheme finder" : key,
      );
    }
  }
  for (const el of document.querySelectorAll(
    "header [aria-label],#hero [aria-label],#close",
  )) {
    if (!originals.has(el)) originals.set(el, el.getAttribute("aria-label"));
    el.setAttribute("aria-label", t(originals.get(el)));
    if (el.hasAttribute("title")) el.title = t(originals.get(el));
  }
  const h1 = $("h1");
  if (locale === english) {
    const em = document.createElement("em");
    em.textContent = "for you";
    h1.replaceChildren("Find the right scheme ", em);
  } else h1.textContent = t("Find the right scheme for you");
  $("#hero textarea").placeholder = t(
    "I’m a farmer looking for help with irrigation…",
  );
  const auto = $("#inputLanguage option[value='auto']");
  if (auto) auto.textContent = t("Auto-detect");
  document.title = "SchemeSetu · " + t("Government scheme finder");
  document.documentElement.lang = locale.split("-")[0];
  document.documentElement.dir = ["ur-IN", "sd-IN", "ks-IN"].includes(locale)
    ? "rtl"
    : "ltr";
}
export async function initLocale(enabled, changed) {
  inputOptions($("#inputLanguage"), enabled);
  for (const [code, name] of Object.entries(languages)) {
    if (enabled || code === english || packs.has(code))
      selector.add(new Option(name, code));
  }
  const saved = localStorage.getItem("schemeLocale");
  selector.value =
    supported(saved) && (enabled || packs.has(saved)) ? saved : english;
  async function change() {
    const target = selector.value;
    selector.disabled = true;
    const status = $("#status");
    if (target !== english && !packs.has(target))
      status.textContent = t("Translating…");
    try {
      await getLabels(target);
      locale = target;
      localStorage.setItem("schemeLocale", locale);
      applyStatic();
      status.textContent = "";
      if (!enabled)
        $("#hero > p").textContent = t(
          "Use English to search without Sarvam AI.",
        );
      $("#privacyLine").hidden = !enabled;
      changed();
    } catch {
      selector.value = locale;
      status.textContent = t("Translation unavailable. Showing the original.");
    } finally {
      selector.disabled = false;
    }
  }
  selector.onchange = change;
  await change();
}
