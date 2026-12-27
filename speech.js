import { rows } from "./search.js";
const key = process.env.SARVAM_API_KEY;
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
    { method: "POST", headers, body, signal: AbortSignal.timeout(30000) },
  );
  if (!res.ok) throw Error("Speech failed");
  const data = await res.json();
  return stt ? { text: data.transcript } : { audio: data.audios[0] };
}
