// Keep the browser worker, WASM and language files on the frontend's origin.
// Use the same allowlist for local serving and the static deployment.
export const ocrAssets = new Map();
for (const name of ["tesseract.esm.min.js", "worker.min.js"]) {
  ocrAssets.set("/ocr/" + name, "node_modules/tesseract.js/dist/" + name);
}
for (const prefix of ["", "simd-", "relaxedsimd-"]) {
  const name = "tesseract-core-" + prefix + "lstm.wasm.js";
  ocrAssets.set("/ocr/" + name, "node_modules/tesseract.js-core/" + name);
}
for (const lang of ["eng", "hin", "mar"]) {
  const name = lang + ".traineddata.gz";
  ocrAssets.set(
    "/ocr/" + name,
    "node_modules/@tesseract.js-data/" + lang + "/4.0.0_best_int/" + name,
  );
}
