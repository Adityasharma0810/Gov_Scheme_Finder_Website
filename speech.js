import { rows } from "./search.js";
import { english, supported } from "./public/languages.js";
const key = process.env.SARVAM_API_KEY;

async function post(path, body) {
  if (!key) throw Error("Missing Sarvam configuration");
  const res = await fetch("https://api.sarvam.ai/" + path, {
    method: "POST",
    headers: {
      "api-subscription-key": key,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(25000),
  });
  if (!res.ok) throw Error("Sarvam request failed");
  return res.json();
}

export async function translate(input, source, target) {
  if (
    !supported(source) ||
    !supported(target) ||
    typeof input !== "string" ||
    input.length > 2000
  )
    throw Error("Invalid translation");
  if (source === target || !input.trim()) return input;
  const { translated_text } = await post("translate", {
    input,
    source_language_code: source,
    target_language_code: target,
    model: "sarvam-translate:v1",
    numerals_format: "international",
  });
  if (!translated_text?.trim()) throw Error("Empty translation");
  return translated_text.trim();
}

export async function toEnglish(input, language = "auto") {
  let source = language;
  const latin =
    !/[^\p{Script=Latin}\p{Script=Common}\p{Script=Inherited}]/u.test(input);
  if (!input || language === english) return input;
  if (source === "auto") {
    // Preserve direct English access without a key, including scheme acronyms.
    if (latin && (!key || /^[A-Z0-9 ._-]+$/.test(input))) return input;
    try {
      source = (await post("text-lid", { input })).language_code;
    } catch {
      if (latin) return input;
      throw Error("Language detection failed");
    }
    if (source === english && !latin) throw Error("Select an input language");
    if (!source && latin) return input;
  }
  return translate(input, source, english);
}
export async function speech(path, buf, type) {
  const stt = path === "/stt",
    headers = { "api-subscription-key": key };
  let body;
  if (stt) {
    body = new FormData();
    const ext = type.includes("mp4")
      ? "mp4"
      : type.includes("ogg")
        ? "ogg"
        : "webm";
    body.append(
      "file",
      new Blob([buf], { type: type.split(";")[0] }),
      "speech." + ext,
    );
    body.append("model", "saaras:v4");
    body.append("mode", "translate");
  } else {
    headers["Content-Type"] = "application/json";
    const r = rows[JSON.parse(buf).id];
    body = JSON.stringify({
      text: (r.scheme_name + ". " + r.benefits).slice(0, 1200),
      language_code: "en-IN",
      model: "bulbul:v3",
      speaker: "shubh",
    });
  }
  const res = await fetch(
    "https://api.sarvam.ai/" + (stt ? "speech-to-text" : "text-to-speech"),
    { method: "POST", headers, body, signal: AbortSignal.timeout(60000) },
  );
  if (!res.ok) throw Error("Speech failed");
  const data = await res.json();
  return stt ? { text: data.transcript } : { audio: data.audios[0] };
}
