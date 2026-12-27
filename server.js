import { status, start, useLocal } from "./local-patram.js";
import { ask, rankLocal } from "./scheme-assistant.js";
import { speech } from "./speech.js";
import http from "node:http";
import fs from "node:fs";
import { rows, g, shortlist, rerank } from "./search.js";
import { states } from "./terms.js";
import { route } from "./geo.js";
const key = process.env.SARVAM_API_KEY;
const port = Number(process.env.PORT || 3101);
function item(id) {
  return { id, ...rows[id], ...g.nodes[id] };
}
http
  .createServer(async (req, res) => {
    const send = (data, status = 200) => {
      res.writeHead(status, { "Content-Type": "application/json" });
      res.end(JSON.stringify(data));
    };
    try {
      const path = req.url;
      if (
        !["127.0.0.1:" + port, "localhost:" + port].includes(
          req.headers.host,
        ) ||
        (req.headers.origin &&
          req.headers.origin !== "http://" + req.headers.host)
      )
        return send({}, 403);
      if (path === "/patram") return send(status());
      if (path === "/info")
        return send({
          states,
          districts: g.districts,
          count: Object.keys(g.nodes).length,
          voice: !!key,
          local: useLocal,
          categories: Object.entries(g.categories).map(([k, v]) => [
            k,
            v.length,
          ]),
        });
      if (req.method === "GET") {
        const file =
          path === "/"
            ? "public/index.html"
            : ["/style.css", "/app.js", "/land.svg"].includes(path)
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
        req.headers["sec-fetch-site"] === "cross-site"
      )
        return send({}, 403);
      const chunks = [];
      let size = 0;
      for await (const chunk of req) {
        if ((size += chunk.length) > 4000000) return send({}, 413);
        chunks.push(chunk);
      }
      const buf = Buffer.concat(chunks);
      if (["/stt", "/tts"].includes(path))
        return key
          ? send(await speech(path, buf, req.headers["content-type"]))
          : send({}, 503);
      const {
        id,
        history = [],
        q = "",
        region = "",
        district = "",
        category = "",
        offset = 0,
        ids = [],
      } = JSON.parse(buf);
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
        if (!useLocal) return send({ error: "Local model unavailable" }, 503);
        try {
          return send(await ask(rows[id], q.trim(), history));
        } catch (e) {
          console.warn("Patram question failed", e.message);
          return send({ error: "No verified answer available" }, 503);
        }
      }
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
      if (geo.options) return send({ options: geo.options, items: [] });
      let list = shortlist(q, geo.region, category, geo.district),
        mode = "Catalogue";
      if (q && list.length) {
        mode = "Catalogue matches · Patram unavailable";
        try {
          const need = [q, geo.region, geo.district, category]
            .filter(Boolean)
            .join(" ");
          list = useLocal
            ? await rankLocal(list, need, rows, g.nodes)
            : await rerank(list, need);
          mode = useLocal ? "Patram 1.5 · 3-bit" : "Patram 1.5";
        } catch {
          console.warn("Patram unavailable or invalid reply. Using index.");
        }
      }
      send({
        mode,
        ...geo,
        total: list.length,
        items: list.slice(offset, offset + 12).map(item),
      });
    } catch {
      send({ error: "Request failed" }, 502);
    }
  })
  .listen(port, "127.0.0.1", () => {
    console.log("http://127.0.0.1:" + port);
    start();
  });
