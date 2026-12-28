import { chat, remoteGenerate } from "./patram-chat.mjs";
import { status, useLocal } from "./local-patram.js";
import { ask, evidence, rankLocal } from "./scheme-assistant.js";
import { speech, translate, toEnglish } from "./speech.js";
import { english, supported } from "./public/languages.js";
import {
  hasIdentifier,
  maxImages,
  maxSnippet,
} from "./public/document-rules.js";
import fs from "node:fs";
import { rows, g, shortlist, rerank } from "./search.js";
import { states } from "./terms.js";
import { route } from "./geo.js";
import { ocrAssets } from "./ocr-assets.js";
const key = process.env.SARVAM_API_KEY;
const port = Number(process.env.PORT || 3101);
const render = process.env.RENDER === "true";
const hosted = render || process.env.VERCEL === "1";
const host = render ? process.env.RENDER_EXTERNAL_HOSTNAME : null;
if (render && !host) throw Error("Missing Render hostname");
const frontend = process.env.FRONTEND_ORIGIN?.trim().replace(/\/$/, "");
if (
  frontend &&
  (new URL(frontend).origin !== frontend || !frontend.startsWith("https://"))
)
  throw Error("FRONTEND_ORIGIN must be one exact HTTPS origin.");
const infer = chat ? remoteGenerate : undefined;
const backend = useLocal
  ? "local"
  : chat
    ? process.env.PATRAM_BACKEND
    : process.env.PATRAM_URL ||
        (!hosted && process.env.PATRAM_BACKEND === "remote")
      ? "remote"
      : "catalogue";
const modelLabel =
  useLocal || process.env.PATRAM_BACKEND === "hf"
    ? "Patram 1.5 · 3-bit"
    : "Patram 1.5";
// Instance-wide budgets for a small public demo, independent of proxy headers.
const used = { voice: 0, model: 0, post: 0, translation: 0 };
setInterval(() => {
  used.voice = used.model = used.post = used.translation = 0;
}, 60000).unref();
const over = (type, limit) => hosted && ++used[type] > limit;
function item(id) {
  return { id, ...rows[id], ...g.nodes[id] };
}
export async function handleRequest(req, res, vercel = false) {
  const send = (data, status = 200) => {
    res.writeHead(status, {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    });
    res.end(JSON.stringify(data));
  };
  try {
    const url = new URL(req.url, "http://localhost");
    const path =
      vercel && url.pathname === "/api/schemes"
        ? "/" + (req.query?.route || url.searchParams.get("route") || "")
        : url.pathname;
    if (path === "/healthz" && req.method === "GET") return send({ ok: true });
    const origin = req.headers.origin;
    const expectedHost = vercel
      ? Boolean(req.headers.host)
      : render
        ? req.headers.host === host
        : ["localhost:" + port, "127.0.0.1:" + port].includes(req.headers.host);
    const same = (vercel || render ? "https://" : "http://") + req.headers.host;
    const allowedFrontend = render && frontend && origin === frontend;
    res.setHeader("Vary", "Origin");
    if (!expectedHost || (origin && origin !== same && !allowedFrontend))
      return send({}, 403);
    if (allowedFrontend) {
      res.setHeader("Access-Control-Allow-Origin", frontend);
      res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
      res.setHeader("Access-Control-Allow-Headers", "Content-Type");
      if (req.method === "OPTIONS") {
        res.writeHead(204);
        return res.end();
      }
    }
    if ((hosted || vercel) && req.method === "POST" && !origin)
      return send({}, 403);
    if (req.method === "POST" && over("post", 120)) return send({}, 429);
    if (path === "/patram")
      return send(
        useLocal
          ? { ...status(), backend }
          : {
              status: backend === "catalogue" ? "unavailable" : "configured",
              backend,
            },
      );
    if (path === "/info")
      return send({
        states,
        districts: g.districts,
        count: Object.keys(g.nodes).length,
        voice: !!key,
        local: useLocal,
        backend,
        chat,
        categories: Object.entries(g.categories).map(([k, v]) => [k, v.length]),
      });
    if (req.method === "GET") {
      if (vercel) return send({}, 404);
      if (ocrAssets.has(path)) {
        const file = ocrAssets.get(path);
        if (!fs.existsSync(file)) return send({}, 404);
        res.setHeader(
          "Content-Type",
          file.endsWith(".js") ? "text/javascript" : "application/gzip",
        );
        res.setHeader("Cache-Control", "public, max-age=86400");
        return fs.createReadStream(file).pipe(res);
      }
      const file =
        path === "/"
          ? "public/index.html"
          : [
                "/style.css",
                "/app.js",
                "/documents.js",
                "/document-rules.js",
                "/land.svg",
                "/languages.js",
                "/locale.js",
                "/labels.js",
              ].includes(path)
            ? "public" + path
            : /^\/[a-z0-9-]+\.svg$/.test(path)
              ? "node_modules/lucide-static/icons" + path
              : null;
      if (!file || !fs.existsSync(file)) return send({}, 404);
      res.setHeader(
        "Content-Type",
        {
          html: "text/html",
          js: "text/javascript",
          css: "text/css",
          svg: "image/svg+xml",
        }[file.split(".").pop()] + "; charset=utf-8",
      );
      return fs.createReadStream(file).pipe(res);
    }
    if (
      req.method !== "POST" ||
      (req.headers["sec-fetch-site"] === "cross-site" && !allowedFrontend)
    )
      return send({}, 403);
    let buf;
    if (vercel && req.body !== undefined) {
      const data = req.body;
      buf = Buffer.isBuffer(data)
        ? data
        : Buffer.from(typeof data === "string" ? data : JSON.stringify(data));
      if (buf.length > 4000000) return send({}, 413);
    } else {
      const chunks = [];
      let size = 0;
      for await (const chunk of req) {
        if ((size += chunk.length) > 4000000) return send({}, 413);
        chunks.push(chunk);
      }
      buf = Buffer.concat(chunks);
    }
    if (["/stt", "/tts"].includes(path))
      return over("voice", 10)
        ? send({}, 429)
        : key
          ? send(await speech(path, buf, req.headers["content-type"]))
          : send({}, 503);
    let payload;
    try {
      payload = JSON.parse(buf);
      if (!payload || typeof payload !== "object" || Array.isArray(payload))
        return send({}, 400);
    } catch {
      return send({}, 400);
    }
    if (path === "/translate") {
      const { text, target } = payload;
      if (
        typeof text !== "string" ||
        !text.trim() ||
        text.length > 2000 ||
        !supported(target)
      )
        return send({}, 400);
      if (!key) return send({}, 503);
      if (over("translation", 45)) return send({}, 429);
      return send({ text: await translate(text, english, target) });
    }
    const {
      id,
      history = [],
      documents = [],
      q: original = "",
      language = "auto",
      region = "",
      district = "",
      category = "",
      offset = 0,
      ids = [],
    } = payload;
    let q = original;
    let translation = {};
    if (path === "/search" || path === "/ask") {
      const limit = path === "/ask" ? 480 : 600;
      if (
        typeof original !== "string" ||
        original.length > limit ||
        (language !== "auto" && !supported(language))
      )
        return send({}, 400);
      if (
        path === "/ask" &&
        (!Number.isInteger(id) ||
          !g.nodes[id] ||
          !Array.isArray(documents) ||
          documents.length > maxImages ||
          documents.some(
            (text) =>
              typeof text !== "string" ||
              !text.trim() ||
              text.length > maxSnippet ||
              hasIdentifier(text) ||
              /^data:/i.test(text.trim()),
          ))
      )
        return send({}, 400);
      if (original.trim() && language !== english) {
        if (key && over("translation", 45))
          return send({ error: "translation" }, 429);
        try {
          q = await toEnglish(original.trim(), language);
          if (q.length > limit) return send({ error: "too_long" }, 422);
          if (q !== original.trim()) translation = { englishQuery: q };
        } catch {
          return send({ error: "translation" }, 422);
        }
      }
    }
    if (path === "/ask") {
      if (
        !Number.isInteger(id) ||
        !g.nodes[id] ||
        typeof q !== "string" ||
        !q.trim() ||
        q.length > 480 ||
        !Array.isArray(history) ||
        history.length > 2 ||
        !history.every(
          (h) =>
            h &&
            typeof h.question === "string" &&
            h.question.length <= 480 &&
            typeof h.answer === "string" &&
            h.answer.length <= 2000,
        )
      )
        return send({}, 400);
      // Translate reviewed document text separately. The question can be in
      // another language, or an already-transcribed English voice question.
      const snippets = [];
      for (const text of documents) {
        let value = text.trim().replace(/\s+/gu, " ");
        if (
          /[^\p{Script=Latin}\p{Script=Common}\p{Script=Inherited}]/u.test(
            value,
          )
        ) {
          if (key && over("translation", 45))
            return send({ error: "translation" }, 429);
          try {
            value = await toEnglish(value);
          } catch {
            return send({ error: "translation" }, 422);
          }
          if (value.length > maxSnippet || hasIdentifier(value))
            return send({ error: "too_long" }, 422);
        }
        snippets.push(value);
      }
      if (!useLocal && !chat) {
        if (payload.excerptsOnly !== true)
          return send({ error: "Model unavailable" }, 503);
        return send({
          ...translation,
          sources: evidence(rows[id], q.trim(), history, snippets),
          backend: "catalogue",
        });
      }
      if (over("model", 20)) return send({}, 429);
      try {
        return send({
          ...(await ask(rows[id], q.trim(), history, infer, snippets)),
          ...translation,
          mode: modelLabel,
          backend,
        });
      } catch (e) {
        console.warn("Patram question failed", e.message);
        return send({ error: "No verified answer available" }, 503);
      }
    }
    if (path === "/saved" && (!Array.isArray(ids) || ids.length > rows.length))
      return send({}, 400);
    if (path === "/saved")
      return send({
        items: ids
          .filter((id) => Number.isInteger(id) && g.nodes[id])
          .slice(0, rows.length)
          .map(item),
      });
    if (
      !Number.isSafeInteger(offset) ||
      offset < 0 ||
      path !== "/search" ||
      typeof q !== "string" ||
      q.length > 600 ||
      (region && !states.includes(region)) ||
      (category && !Object.hasOwn(g.categories, category))
    )
      return send({}, 400);
    if (district && !g.districts[region]?.includes(district))
      return send({}, 400);
    const geo = route(q, region, district);
    if (geo.options)
      return send({ ...translation, options: geo.options, items: [] });
    let list = shortlist(q, geo.region, category, geo.district),
      mode = "Catalogue";
    const attempted = Boolean(q && list.length && backend !== "catalogue");
    if (attempted) {
      mode = "Catalogue matches · Patram unavailable";
      try {
        if (over("model", 20)) throw Error("Model busy");
        const need = [q, geo.region, geo.district, category]
          .filter(Boolean)
          .join(" ");
        list =
          useLocal || chat
            ? await rankLocal(list, need, rows, g.nodes, infer)
            : await rerank(list, need);
        mode = modelLabel;
      } catch {
        console.warn("Patram unavailable or invalid reply. Using index.");
      }
    }
    send({
      ...translation,
      mode,
      backend: mode === modelLabel ? backend : "catalogue",
      fallback: attempted && mode !== modelLabel,
      ...geo,
      total: list.length,
      items: list.slice(offset, offset + 12).map(item),
    });
  } catch {
    send({ error: "Request failed" }, 502);
  }
}
