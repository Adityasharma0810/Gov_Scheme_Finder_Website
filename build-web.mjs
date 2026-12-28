import {
  cpSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
  readdirSync,
} from "node:fs";

// Validate the catalogue before publishing, instead of failing on the first request.
import { rows, g } from "./search.js";
import { districts } from "./geo.js";
import { ocrAssets } from "./ocr-assets.js";
if (
  !rows.length ||
  !Object.keys(g.nodes).length ||
  !Object.keys(districts).length
)
  throw Error("Empty scheme catalogue or district directory.");
const origin = process.env.API_ORIGIN?.trim().replace(/\/$/, "") || "";
if (
  origin &&
  (!URL.canParse(origin) ||
    !origin.startsWith("https://") ||
    new URL(origin).origin !== origin)
)
  throw Error(
    "Use an HTTPS Render origin or leave API_ORIGIN empty for Vercel.",
  );
mkdirSync("dist", { recursive: true });
const html = readFileSync("public/index.html", "utf8");
const app = readFileSync("public/app.js", "utf8");
writeFileSync(
  "dist/index.html",
  html.replace(
    '<meta charset="utf-8"',
    '<meta name="api-origin" content="' + origin + '" /><meta charset="utf-8"',
  ),
);
for (const name of [
  "style.css",
  "land.svg",
  "app.js",
  "documents.js",
  "document-rules.js",
  "languages.js",
  "locale.js",
  "labels.js",
])
  cpSync("public/" + name, "dist/" + name);
for (const [url, file] of ocrAssets) cpSync(file, "dist" + url);
const icons = "node_modules/lucide-static/icons";
for (const file of readdirSync(icons)) {
  if (
    file.endsWith(".svg") &&
    (app + html).includes('"' + file.slice(0, -4) + '"')
  )
    cpSync(icons + "/" + file, "dist/" + file);
}
console.log("Built SchemeSetu for " + (origin || "the same-origin Vercel API"));
