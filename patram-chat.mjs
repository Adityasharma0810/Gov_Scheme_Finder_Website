// Both hosted backends use the same short, evidence-based prompts as local Patram.
const url = process.env.PATRAM_URL;
const hf = process.env.PATRAM_BACKEND === "hf";
export const chat = hf || process.env.PATRAM_BACKEND === "chat";
if (
  chat &&
  (!url || new URL(url).protocol !== "https:" || !process.env.PATRAM_KEY)
)
  throw Error(
    "Hosted Patram requires a full HTTPS PATRAM_URL and a server-side PATRAM_KEY.",
  );

export async function remoteGenerate(text, limit) {
  const started = performance.now();
  const response = await fetch(url, {
    method: "POST",
    redirect: "error",
    signal: AbortSignal.timeout(90000),
    headers: {
      "Content-Type": "application/json",
      Authorization: "Bearer " + process.env.PATRAM_KEY,
    },
    body: JSON.stringify(
      hf
        ? { inputs: text, parameters: { max_new_tokens: limit } }
        : {
            model: process.env.PATRAM_MODEL || "bharatgenai/Patram1.5-7B",
            temperature: 0,
            max_tokens: limit,
            stream: false,
            messages: [{ role: "user", content: text }],
          },
    ),
  });
  if (!response.ok) throw Error("Patram request failed");
  const result = await response.json();
  const answer = hf
    ? (Array.isArray(result) ? result[0] : result)?.generated_text
    : result.choices?.[0]?.message?.content;
  if (typeof answer !== "string" || !answer.trim() || answer.length > 4000)
    throw Error("Invalid Patram response");
  return {
    answer: answer.trim(),
    seconds: (performance.now() - started) / 1000,
  };
}
