import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { createInterface } from "node:readline";

const python =
  process.env.PATRAM_PYTHON ||
  (process.platform === "win32"
    ? ".venv/Scripts/python.exe"
    : ".venv/bin/python");
function installed() {
  const folder = "models/Patram15-HQQ-3bit/";
  const index = folder + "model.safetensors.index.json";
  if (!existsSync(index)) return false;
  const files = new Set(
    Object.values(JSON.parse(readFileSync(index, "utf8")).weight_map),
  );
  return (
    files.size > 0 && [...files].every((name) => existsSync(folder + name))
  );
}
export const useLocal =
  process.env.RENDER !== "true" &&
  process.env.VERCEL !== "1" &&
  !["remote", "chat", "hf"].includes(process.env.PATRAM_BACKEND) &&
  installed();
let state = { status: useLocal ? "starting" : "unavailable" };
let worker, timer, active;
const waiting = [];
export function status() {
  return { ...state, busy: Boolean(active) };
}

function fail(err) {
  clearTimeout(timer);
  state = { status: "offline" };
  active?.reject(err);
  active = null;
  for (const job of waiting.splice(0)) job.reject(err);
  worker?.kill();
  worker = null;
}

function dispatch() {
  if (state.status !== "ready" || active || !waiting.length) return;
  active = waiting.shift();
  worker.stdin.write(JSON.stringify(active.request) + "\n");
  timer = setTimeout(
    () => fail(Error("Patram timeout")),
    state.device === "cuda" ? 120000 : 480000,
  );
}

export function start() {
  if (!useLocal || worker) return;
  state = { status: "starting" };
  const proc = (worker = spawn(
    python,
    ["-X", "utf8", "-u", "patram_runtime.py"],
    { windowsHide: true, stdio: ["pipe", "pipe", "inherit"] },
  ));
  const lost = () => {
    if (worker === proc) fail(Error("Local Patram stopped"));
  };
  proc.on("error", lost);
  proc.stdin.on("error", lost);
  proc.on("close", lost);
  timer = setTimeout(() => fail(Error("Model startup timeout")), 180000);
  createInterface({ input: proc.stdout }).on("line", (line) => {
    if (worker !== proc) return;
    let data;
    try {
      data = JSON.parse(line);
    } catch {
      return;
    }
    if (data.ready) {
      clearTimeout(timer);
      state = { status: "ready", ...data.ready };
      console.log("Patram ready", state);
    } else if (active) {
      clearTimeout(timer);
      if (data.error || !data.answer)
        active.reject(Error(data.error || "No response"));
      else active.resolve(data);
      active = null;
    }
    dispatch();
  });
}
process.once("exit", () => worker?.kill());

export function generate(text, limit) {
  if (!useLocal || waiting.length >= 3)
    return Promise.reject(Error("Patram unavailable or busy"));
  start();
  return new Promise((resolve, reject) => {
    waiting.push({ request: { text, limit }, resolve, reject });
    dispatch();
  });
}
