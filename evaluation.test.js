import { readFileSync, readdirSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { parse } from "csv-parse/sync";
import { ask } from "./scheme-assistant.js";
import { rows } from "./search.js";

const directory = new URL("./evaluation/", import.meta.url);
const read = (file) => readFileSync(new URL(file, directory), "utf8");
const fixture = JSON.parse(read("scheme-checks.json"));
const metrics = JSON.parse(read("measurements.json"));
const run = JSON.parse(read("energy-run.json"));

// This checks the display logic on stored outputs. No inference or network calls.
test("SchemeSetu formats 30 captured scheme answers using the original scoring rules", async () => {
  assert.equal(new Set(fixture.answers.map((item) => item.id)).size, 30);
  let raw = 0;
  let matched = 0;
  for (const item of fixture.answers) {
    const { id, question, model, displayed, pattern } = item;
    const rule = new RegExp(pattern, "is");
    assert.equal(rule.test(model), item.rawMatch);
    const result = await ask(rows[id], question, [], async () => ({
      answer: model,
    }));
    assert.equal(result.answer, displayed, "record " + id);
    assert.equal(rule.test(result.answer), item.match);
    raw += Number(rule.test(model));
    matched += Number(rule.test(result.answer));
  }
  assert.equal(raw, 29);
  assert.equal(matched, fixture.matched);
  assert.equal(matched, fixture.total);
});

test("the 30 PDFs, CSV, app and energy run refer to the same cases", () => {
  const csv = parse(read("results.csv"), { columns: true });
  const index = read("README.md");
  const documents = readdirSync(new URL("documents/", directory));
  assert.equal(csv.length, 30);
  assert.equal(run.results.length, 30);
  assert.equal(documents.filter((name) => name.endsWith(".pdf")).length, 30);
  for (const [i, item] of fixture.answers.entries()) {
    const name = String(i + 1).padStart(2, "0") + "-" + item.id + ".pdf";
    assert.ok(documents.includes(name));
    assert.equal(csv[i].pdf, "documents/" + name);
    assert.ok(index.includes("(" + csv[i].pdf + ")"));
    assert.equal(csv[i].scheme, rows[item.id].scheme_name);
    assert.equal(csv[i].question, item.question);
    assert.equal(csv[i].expected, item.expected);
    assert.equal(csv[i].raw_answer, item.model);
    assert.equal(csv[i].displayed_answer, item.displayed);
    assert.equal(run.results[i].id, item.id);
    assert.equal(run.results[i].answer, item.model);
    assert.equal(Number(csv[i].combined_seconds), item.seconds);
    assert.equal(Number(csv[i].individual_seconds), run.results[i].seconds);
  }
  for (const [field, report] of Object.entries(metrics.by_field)) {
    const cases = fixture.answers.filter((item) => item.field === field);
    assert.equal(cases.length, 10);
    assert.equal(
      report.raw_matches,
      cases.filter((item) => item.rawMatch).length,
    );
    assert.equal(report.app_matches, cases.filter((item) => item.match).length);
  }
});

test("reported throughput, latency and cost agree with the raw measurements", () => {
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, a + " vs " + b);
  for (const [summary, records] of [
    [metrics.combined_pdf, fixture.answers],
    [metrics.individual_pdfs, run.results],
  ]) {
    const times = records.map((row) => row.seconds).sort((a, b) => a - b);
    assert.ok(times.every((t) => t > 0));
    assert.equal(summary.pages, times.length);
    assert.ok(summary.elapsed_s >= times.reduce((a, b) => a + b, 0));
    close(summary.pages_per_min, (60 * times.length) / summary.elapsed_s);
    close(summary.median_s, (times[14] + times[15]) / 2);
    close(summary.p95_s, times[28]);
  }
  assert.equal(metrics.individual_pdfs.elapsed_s, run.elapsed_s);
  assert.equal(
    metrics.individual_pdfs.peak_allocated_MiB,
    run.peak_allocated_MiB,
  );
  const gpu = metrics.gpu_electricity;
  assert.ok(run.end_mJ > run.start_mJ);
  assert.equal(gpu.gpu_mJ, run.end_mJ - run.start_mJ);
  const wh = gpu.gpu_mJ / 3_600_000;
  close(gpu.gpu_Wh, wh);
  close(
    gpu.gpu_INR_per_1000_pages,
    (wh * gpu.tariff_INR_per_kWh) / run.results.length,
  );
  const desk = metrics.shared_laptop;
  const laptop = desk.price_INR / (desk.years * desk.days_per_year);
  const power =
    (desk.assumed_watts * desk.hours_per_day * desk.tariff_INR_per_kWh) / 1000;
  close(desk.hardware_INR_per_day, laptop);
  close(desk.power_INR_per_day, power);
  for (const point of desk.scenarios) {
    const cost = (laptop + power) / point.pages_per_day;
    close(point.INR_per_page, cost);
    close(point.INR_per_1000_pages, 1000 * cost);
  }
});
