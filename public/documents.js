import { hasIdentifier, maxImages, maxSnippet } from "./document-rules.js";

async function reader() {
  const { default: Tesseract } = await import("/ocr/tesseract.esm.min.js");
  const base = location.origin + "/ocr";
  return Tesseract.createWorker(["eng", "hin", "mar"], 1, {
    workerPath: base + "/worker.min.js",
    workerBlobURL: false,
    corePath: base,
    langPath: base,
    cacheMethod: "none",
    errorHandler() {}, // The caller handles rejected jobs without logging OCR text.
  });
}

export function attachDocuments(form, input, t) {
  const picker = form.querySelector("#docPicker");
  const attach = form.querySelector("#attachImages");
  const review = form.querySelector("#docReview");
  const list = form.querySelector("#docList");
  const confirm = form.querySelector("#docConfirmed");
  const status = form.querySelector("#docStatus");
  const entries = new Set();
  const hint = input.placeholder;
  let running,
    locked = false;

  function sync() {
    const count = entries.size;
    review.hidden = !count;
    input.required = !count;
    input.placeholder = count ? t("What documents am I still missing?") : hint;
    attach.disabled = locked || count >= maxImages;
    confirm.disabled = locked || Array.from(entries).some((e) => e.pending);
    for (const entry of entries) {
      entry.field.disabled = locked || entry.pending;
      entry.remove.disabled = locked;
    }
  }

  function discard(entry) {
    entries.delete(entry);
    URL.revokeObjectURL(entry.url);
    entry.row.remove();
    status.textContent = "";
    confirm.checked = false;
    if (!entries.size && running) running.abort();
    sync();
  }
  confirm.onchange = () => {
    status.textContent = "";
  };

  // Read sequentially to avoid running several WASM engines on a phone.
  async function processQueue() {
    if (running) return;
    const controller = new AbortController();
    const { signal } = controller;
    running = controller;
    let worker;
    const timer = setTimeout(() => controller.abort(), 90000);
    const interrupted = new Promise((_, reject) =>
      signal.addEventListener("abort", () => reject(Error("Cancelled")), {
        once: true,
      }),
    );
    try {
      const starting = reader().then((w) => {
        if (signal.aborted) return w.terminate();
        return w;
      });
      worker = await Promise.race([starting, interrupted]);
      for (const entry of entries) {
        if (!entry.pending || signal.aborted) continue;
        try {
          await Promise.race([entry.preview.decode(), interrupted]);
          const { naturalWidth: w, naturalHeight: h } = entry.preview;
          if (!w || !h || w * h > 40000000) throw Error("Invalid dimensions");
          const scale = Math.min(1, 2000 / Math.max(w, h));
          const page = document.createElement("canvas");
          page.width = Math.round(w * scale);
          page.height = Math.round(h * scale);
          const ctx = page.getContext("2d");
          ctx.fillStyle = "white";
          ctx.fillRect(0, 0, page.width, page.height);
          ctx.drawImage(entry.preview, 0, 0, page.width, page.height);
          const { data } = await Promise.race([
            worker.recognize(page),
            interrupted,
          ]);
          if (!entries.has(entry)) continue;
          entry.field.value = data.text.trim().replace(/\s+/gu, " ");
        } catch {
          if (signal.aborted) break;
        }
        if (entries.has(entry)) finish(entry);
      }
    } catch {
      // A missing worker or language pack should still allow manual correction.
    } finally {
      clearTimeout(timer);
      worker?.terminate();
      running = null;
      if (status.textContent === t("Reading on this device…"))
        status.textContent = "";
      for (const entry of entries) if (entry.pending) finish(entry);
      sync();
    }
  }

  function finish(entry) {
    entry.pending = false;
    entry.field.placeholder = t("Type the document name");
    if (!entry.field.value)
      entry.message.textContent = t(
        "Could not read this image. Type the document name or remove it.",
      );
    else check(entry);
  }
  function check(entry) {
    // Keep wrapped text visible during review, especially beside a phone thumbnail.
    entry.field.style.height = "auto";
    entry.field.style.height =
      Math.min(240, entry.field.scrollHeight + 2) + "px";
    const text = entry.field.value.trim();
    const issue = !text
      ? "Type the document name"
      : hasIdentifier(text)
        ? "Remove ID numbers, phone numbers and email addresses."
        : text.length > maxSnippet
          ? "Keep only the relevant text (160 characters per image)."
          : "";
    entry.message.textContent = issue ? t(issue) : "";
    entry.field.setAttribute("aria-invalid", String(!!issue));
    return !issue;
  }

  function add(files) {
    if (locked || !files.length) return;
    if (
      files.length + entries.size > maxImages ||
      files.some(
        (file) =>
          !["image/jpeg", "image/png", "image/webp"].includes(file.type) ||
          !file.size ||
          file.size > 8 * 1024 ** 2,
      )
    ) {
      status.textContent = t(
        "Choose up to 3 JPG, PNG or WebP images, up to 8 MB each.",
      );
      return;
    }
    status.textContent = "";
    confirm.checked = false;
    for (const file of files) {
      const row = form
        .querySelector("#docTemplate")
        .content.firstElementChild.cloneNode(true);
      const preview = row.querySelector("img");
      const field = row.querySelector("textarea");
      const remove = row.querySelector("button");
      const message = row.querySelector("small");
      const url = URL.createObjectURL(file);
      const entry = {
        row,
        preview,
        field,
        remove,
        message,
        url,
        pending: true,
      };
      preview.src = url;
      preview.alt = t("Document preview");
      field.ariaLabel = t("Text from image");
      field.placeholder = t("Reading on this device…");
      field.oninput = () => {
        confirm.checked = false;
        status.textContent = "";
        check(entry);
      };
      remove.title = remove.ariaLabel = t("Remove image");
      remove.onclick = () => discard(entry);
      entries.add(entry);
      list.append(row);
    }
    sync();
    processQueue();
  }
  attach.onclick = () => picker.click();
  picker.onchange = () => {
    add(Array.from(picker.files));
    picker.value = "";
  };
  input.onpaste = (event) => {
    if (event.clipboardData.files.length) {
      event.preventDefault();
      add(Array.from(event.clipboardData.files));
    }
  };
  return {
    clear() {
      for (const entry of entries) discard(entry);
      status.textContent = "";
    },
    lock(on) {
      locked = on;
      sync();
    },
    read() {
      if (!entries.size) return [];
      if (confirm.disabled) {
        status.textContent = t("Reading on this device…");
        return null;
      }
      status.textContent = "";
      for (const entry of entries) {
        if (!check(entry)) {
          entry.field.focus();
          return null;
        }
      }
      if (!confirm.checked) {
        status.textContent = t(
          "Review the text and tick the box before sending.",
        );
        confirm.focus();
        return null;
      }
      return Array.from(entries, (entry) => entry.field.value.trim());
    },
  };
}
