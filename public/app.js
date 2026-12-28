import { english } from "./languages.js";
import { attachDocuments } from "./documents.js";
import {
  t,
  locale,
  initLocale,
  inputOptions,
  localText,
  localizeResults,
} from "./locale.js";
const $ = (s) => document.querySelector(s),
  grid = $("#grid"),
  msg = $("#message"),
  state = $("#state"),
  district = $("#district"),
  query = $("textarea"),
  dialog = $("dialog"),
  status = $("#status"),
  more = $("#more");
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
const html = (key) => esc(t(key));
const icon = (name) => '<i data-i="' + name + '"></i>';
function icons() {
  document
    .querySelectorAll("i[data-i]")
    .forEach((i) =>
      i.style.setProperty("--src", "url(/" + i.dataset.i + ".svg)"),
    );
}
const apiOrigin =
  document.querySelector('meta[name="api-origin"]')?.content || "";
async function api(path, data) {
  const response = await fetch(
    apiOrigin + "/" + path,
    data
      ? {
          method: "POST",
          body: data instanceof Blob ? data : JSON.stringify(data),
        }
      : {},
  );
  if (!response.ok) {
    const { error } = await response.json().catch(() => ({}));
    throw Error(error || "request failed");
  }
  return response.json();
}
const loading = setTimeout(() => {
  msg.textContent =
    "Connecting to the scheme catalogue. The first visit may take a minute…";
}, 1500);
const info = await api("info")
  .catch((error) => {
    msg.textContent =
      "Could not reach the catalogue. Please refresh in a minute.";
    throw error;
  })
  .finally(() => clearTimeout(loading));
function sourceLabel(backend) {
  return t(
    {
      local: "Local",
      hf: "Hugging Face API",
      chat: "Remote API",
      remote: "Remote API",
      catalogue: "Catalogue only",
    }[backend] || "Unknown source",
  );
}
let refreshModel;
async function modelState(outcome = "configured") {
  const target = $("#modelState");
  const source = sourceLabel(info.backend);
  target.hidden = false;
  if (info.backend === "catalogue") {
    target.textContent = source;
    target.className = "catalogue";
    return;
  }
  target.className = outcome;
  target.textContent =
    outcome === "failed"
      ? source + " · " + t("Last request failed")
      : "Patram 1.5 · " + source;
  target.title = outcome === "configured" ? "Configured model source" : "";
  if (!info.local) return;
  clearTimeout(refreshModel);
  try {
    const data = await api("patram");
    target.className = data.status;
    target.textContent =
      "Patram 1.5 · " +
      t("Local") +
      " " +
      (data.status === "ready"
        ? data.device === "cuda"
          ? "GPU + RAM"
          : "CPU"
        : data.status === "starting"
          ? "· Loading…"
          : "· Offline");
    target.title = data.gpu || "Local 3-bit checkpoint";
    if (data.status === "starting") refreshModel = setTimeout(modelState, 2000);
  } catch {
    target.textContent = "Local · Status unavailable";
    target.className = "failed";
  }
}
let lastRequest, redraw, cancelRecording, clearDocuments;
function translationError(error) {
  if (error.message === "too_long")
    return t("Translation is too long. Shorten the question.");
  if (error.message === "translation")
    return t(
      "Could not translate. Choose the input language or enter English.",
    );
}
let saved = new Set(JSON.parse(localStorage.schemes || "[]")),
  audio,
  recorder,
  seq = 0;
function update() {
  localStorage.schemes = JSON.stringify([...saved]);
  $("#count").textContent = saved.size;
  document.querySelectorAll("[data-save]").forEach((b) => {
    const on = saved.has(+b.dataset.save);
    b.innerHTML =
      icon(on ? "bookmark-check" : "bookmark") +
      (b.closest("article") ? html(on ? "Saved" : "Save") : "");
    b.title = t(on ? "Remove from saved" : "Save scheme");
    b.setAttribute("aria-label", b.title);
  });
  icons();
}
for (const s of info.states) state.add(new Option(s, s));
state.onchange = () => {
  district.length = 1;
  district.disabled = !state.value;
  for (const d of info.districts[state.value] || [])
    district.add(new Option(d, d));
};
const cats = [
  [0, "Agriculture", "sprout", "#e5f4de", "#398449"],
  [2, "Education", "graduation-cap", "#e4efff", "#3267b3"],
  [5, "Health & Wellness", "heart-pulse", "#ffe7e5", "#d55957"],
  [3, "Business", "briefcase-business", "#ffefd7", "#bf741c"],
  [4, "Women & Child", "baby", "#fce6f2", "#b54f87"],
  [11, "Housing", "house", "#e2f5f3", "#148278"],
  [6, "Skills & Jobs", "hammer", "#eee8fc", "#7554b0"],
  [1, "Social Welfare", "hand-heart", "#ffeadd", "#bb603e"],
  [7, "Banking & Insurance", "landmark"],
  [8, "Science & IT", "cpu"],
  [9, "Transport", "bus"],
  [10, "Tourism", "map"],
  [12, "Sports & Culture", "trophy"],
  [13, "Law & Justice", "scale"],
  [14, "Sanitation", "droplets"],
];
function browse(all = false) {
  redraw = () => browse(all);
  $("#translatedQuery").textContent = "";
  seq++;
  msg.textContent = "";
  status.textContent = "";
  grid.className = "";
  $("h2").textContent = t("Browse by category");
  more.innerHTML =
    html(all ? "Show fewer" : "View all categories") +
    icon(all ? "arrow-up" : "arrow-right");
  more.onclick = () => browse(!all);
  grid.innerHTML = cats
    .slice(0, all ? 15 : 8)
    .map(
      ([index, title, symbol, bg = "#e7f5ef", ink = "#197869"]) =>
        '<button class="category" data-cat="' +
        index +
        '" style="--bg:' +
        bg +
        ";--ink:" +
        ink +
        '">' +
        icon(symbol) +
        "<span>" +
        html(title) +
        "<small>" +
        info.categories[index][1] +
        " " +
        html("schemes") +
        "</small></span>" +
        icon("chevron-right") +
        "</button>",
    )
    .join("");
  update();
}
function popup(html) {
  $("article").innerHTML = html;
  icons();
  dialog.showModal();
  dialog.scrollTop = 0;
}
$("#close").onclick = () => dialog.close();
dialog.onclose = () => {
  audio?.pause();
  cancelRecording?.();
  clearDocuments?.();
  clearDocuments = null;
  $("article").replaceChildren();
};

$("#how").onclick = () => {
  const lines = [
    [
      "How it works",
      "Describe your work, studies or goal. Choose a state and district to narrow your search.",
    ],
    [
      "How we match",
      "Location matches come from the scheme text. We prioritise district mentions alongside state and central schemes. Check eligibility before applying.",
    ],
    [
      "Voice and privacy",
      "Sarvam AI receives recordings and text for translation. Select English as your input language to skip text detection. Saved schemes stay in this browser.",
    ],
  ];
  popup(
    lines
      .map(([heading, desc], i) => {
        const tag = i ? "h3" : "h2";
        return (
          "<" +
          tag +
          ">" +
          html(heading) +
          "</" +
          tag +
          "><p>" +
          (i === 1
            ? info.count.toLocaleString("en-IN") + " " + html("schemes") + ". "
            : "") +
          html(desc) +
          "</p>"
        );
      })
      .join("") +
      "<p>" +
      html(
        "When available, Patram compares schemes and answers questions using catalogue text. Check the source before applying.",
      ) +
      "</p>" +
      (info.chat || info.backend === "remote"
        ? "<p>" +
          html(
            "Hosted models receive search text, location, questions, recent conversation and scheme excerpts.",
          ) +
          "</p>"
        : ""),
  );
};
function label(r) {
  return r.level === "Central"
    ? html("Central")
    : r.region === "Unspecified"
      ? html("State unspecified")
      : esc(r.region) + " · " + html("inferred");
}
function translateSections() {
  if (locale === english || !info.voice) return;
  const toggle = document.createElement("button");
  toggle.className = "original";
  const title = $("article h2");
  title.after(toggle);
  const target = locale;
  let original = false;
  const nodes = [
    title,
    ...document.querySelectorAll("article h3[id^=section-] + p"),
  ];
  const values = nodes.map((node) => ({ node, source: node.textContent }));
  function display() {
    toggle.textContent = t(original ? "Show translation" : "Show original");
    for (const item of values)
      item.node.textContent = original
        ? item.source
        : item.local || item.source;
  }
  toggle.onclick = () => {
    original = !original;
    display();
  };
  display();
  (async () => {
    for (const item of values) {
      if (!toggle.isConnected || !dialog.open || target !== locale) break;
      try {
        item.local = await localText(item.source, target);
        if (toggle.isConnected) display();
      } catch {
        if (toggle.isConnected)
          $("#notice").textContent = t(
            "Translation unavailable. Showing the original.",
          );
        break;
      }
    }
  })();
}
function detail(r) {
  popup(
    "<small>" +
      label(r) +
      "</small><h2>" +
      esc(r.scheme_name) +
      '</h2><div id="actions"><button data-save="' +
      r.id +
      '"></button><button id="listen">' +
      icon("volume-2") +
      html("Listen to benefits") +
      '</button><a target="_blank" rel="noopener" href="https://www.myscheme.gov.in/schemes/' +
      encodeURIComponent(r.slug) +
      '">' +
      html("Check on myScheme") +
      ' ↗</a></div><p id="notice" role="status"></p>' +
      assistantPanel() +
      Object.entries({
        benefits: "Benefits",
        eligibility: "Eligibility",
        application: "How to apply",
        documents: "Documents",
        details: "Overview",
      })
        .map(
          ([k, v]) =>
            '<h3 id="section-' +
            k +
            '">' +
            html(v) +
            "</h3><p>" +
            esc(r[k] || t("No information provided.")) +
            "</p>",
        )
        .join(""),
  );
  update();
  attachAssistant(r);
  translateSections();
  const listen = $("#listen"),
    note = $("#notice");
  listen.onclick = async () => {
    if (!info.voice) {
      note.textContent = t(
        "Audio playback is unavailable. Read the benefits below.",
      );
      return;
    }
    if (audio && !audio.paused) {
      audio.pause();
      listen.textContent = t("Listen to benefits");
      return;
    }
    try {
      listen.disabled = true;
      listen.textContent = t("Preparing audio…");
      const data = await api("tts", { id: r.id });
      if (!listen.isConnected || !dialog.open) return;
      audio = new Audio("data:audio/wav;base64," + data.audio);
      await audio.play();
      listen.textContent = t("Stop audio");
      audio.onended = () => (listen.textContent = t("Listen to benefits"));
    } catch {
      note.textContent = t("Could not play audio.");
      listen.textContent = t("Retry");
    } finally {
      listen.disabled = false;
    }
  };
}

async function search(category = "", bookmarks = false, offset = 0) {
  const n = ++seq,
    q = category ? "" : query.value.trim();
  if (!offset)
    lastRequest = {
      q,
      language:
        query.dataset.english === q ? english : $("#inputLanguage").value,
      category,
      region: state.value,
      district: district.value,
    };
  status.textContent = "";
  $("#translatedQuery").textContent = "";
  redraw = null;
  grid.className = "results";
  grid.innerHTML = "";
  msg.textContent = t(
    !bookmarks && !category && q && (info.local || info.chat)
      ? "Patram is comparing schemes for you…"
      : "Finding schemes…",
  );
  function heading() {
    $("h2").textContent = bookmarks
      ? t("Saved schemes")
      : t(
          cats.find(([i]) => info.categories[i][0] === category)?.[1] ||
            category ||
            "Suggested schemes",
        );
    more.innerHTML = html("Categories") + icon("arrow-left");
    more.onclick = () => browse();
    icons();
  }
  heading();
  $("#content").scrollIntoView({ behavior: "smooth" });
  try {
    const data = await (bookmarks
      ? api("saved", { ids: [...saved] })
      : api("search", { ...lastRequest, offset }));
    if (n !== seq) return;
    function draw() {
      heading();
      $("#translatedQuery").textContent = data.englishQuery
        ? t("English translation") + " · " + data.englishQuery
        : "";
      if (data.options) {
        msg.textContent =
          t("Choose a state to narrow the search.") +
          " " +
          data.options.join(" or ");
        return;
      }
      const ranked = data.backend && data.backend !== "catalogue";
      if (ranked || data.fallback) modelState(ranked ? "ready" : "failed");
      msg.textContent = bookmarks
        ? t("Saved on this device")
        : [
            ranked
              ? data.mode + " · " + sourceLabel(data.backend)
              : t(data.mode),
            data.district,
            data.region,
            t("Check eligibility before applying."),
          ]
            .filter(Boolean)
            .join(" · ");
      if (!bookmarks && !category && !ranked)
        $("h2").textContent = t("Catalogue matches");
      if (!data.items.length)
        msg.textContent = bookmarks
          ? t("Use the bookmark on a scheme to save it.")
          : t("No matches. Try different words or broaden your location.");
      grid.innerHTML = data.items
        .map(
          (r, i) =>
            '<div class="result"><button data-save="' +
            r.id +
            '"></button><small>' +
            (ranked && i === 0
              ? '<strong class="topPick">' +
                html("Patram’s pick") +
                "</strong> "
              : "") +
            label(r) +
            "</small><h3>" +
            esc(r.scheme_name) +
            "</h3><p>" +
            esc(r.benefits || r.details) +
            '</p><button data-open="' +
            i +
            '">' +
            html("View scheme") +
            " " +
            icon("arrow-right") +
            "</button></div>",
        )
        .join("");
      if (data.total > 12) {
        const pag = document.createElement("div");
        pag.className = "pages";
        for (const [label, target] of [
          ["← " + t("Previous"), offset - 12],
          [
            offset +
              1 +
              "–" +
              (offset + data.items.length) +
              " " +
              t("of") +
              " " +
              data.total,
            null,
          ],
          [t("Next") + " →", offset + 12],
        ]) {
          const b = document.createElement(target === null ? "span" : "button");
          b.textContent = label;
          b.disabled = target < 0 || target >= data.total;
          if (target !== null)
            b.onclick = () => search(category, false, target);
          pag.append(b);
        }
        grid.append(pag);
      }
      grid
        .querySelectorAll("[data-open]")
        .forEach((b) => (b.onclick = () => detail(data.items[b.dataset.open])));
      update();
      if (info.voice) {
        const languageAtRender = locale;
        localizeResults(grid).catch(() => {
          if (n === seq && locale === languageAtRender)
            msg.textContent +=
              " " + t("Translation unavailable. Showing the original.");
        });
      }
    }
    redraw = draw;
    draw();
  } catch (error) {
    if (n === seq)
      msg.textContent =
        translationError(error) || t("Search unavailable. Please try again.");
  }
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.cat) search(info.categories[b.dataset.cat][0]);
  if (b.dataset.save) {
    const id = +b.dataset.save;
    if (saved.has(id)) saved.delete(id);
    else saved.add(id);
    update();
    if ($("h2").textContent === t("Saved schemes")) search("", true);
  }
});
$("#saved").onclick = () => search("", true);
$("form").onsubmit = (e) => {
  e.preventDefault();
  if ($("#submit").disabled) return;
  if (query.value.trim() || state.value) search();
  else {
    status.textContent = t("Describe a need or select a state.");
    query.focus();
  }
};
query.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("form").requestSubmit();
  }
};
document.querySelectorAll("#ideas button").forEach(
  (b) =>
    (b.onclick = () => {
      query.value = b.textContent;
      query.dataset.english = locale === english ? query.value : "";
      const inputLanguage = $("#inputLanguage");
      const selected = inputLanguage.value;
      inputLanguage.value = info.voice ? locale : english;
      if (!info.voice) query.value = b.dataset.prompt;
      search();
      inputLanguage.value = selected;
    }),
);

// Both forms use the same recorder. Only one capture can own the microphone.
function attachMic(button, input, notice, submit) {
  input.addEventListener("input", () => {
    delete input.dataset.english;
  });
  button.onclick = async () => {
    if (!info.voice) {
      notice.textContent = t(
        "Voice input is unavailable. Please type your question.",
      );
      return;
    }
    if (recorder?.state === "recording") {
      recorder.stop();
      return;
    }
    cancelRecording?.();
    let stream,
      session,
      discard = false;
    const chunks = [];
    const release = () => {
      stream?.getTracks().forEach((track) => track.stop());
      button.classList.remove("active");
      button.disabled = false;
      input.readOnly = false;
      submit.disabled = false;
      if (recorder === session) recorder = null;
      if (cancelRecording === cancel) cancelRecording = null;
    };
    const cancel = () => {
      discard = true;
      if (session?.state === "recording") session.stop();
      notice.textContent = "";
      release();
    };
    cancelRecording = cancel;
    input.readOnly = true;
    button.disabled = true;
    submit.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (discard || !button.isConnected) {
        release();
        return;
      }
      recorder = session = new MediaRecorder(stream);
      session.ondataavailable = (e) => chunks.push(e.data);
      session.onstop = async () => {
        if (discard) return;
        stream.getTracks().forEach((track) => track.stop());
        button.classList.remove("active");
        button.disabled = true;
        notice.textContent = t("Transcribing…");
        try {
          const { text } = await api(
            "stt",
            new Blob(chunks, { type: session.mimeType }),
          );
          if (discard || !button.isConnected) return;
          if (!text?.trim() || text.length > input.maxLength) throw Error();
          input.value = text.trim();
          input.dataset.english = input.value;
          notice.textContent = t(
            "Review the English transcript before sending.",
          );
        } catch {
          if (!discard)
            notice.textContent = t(
              "Transcription failed. Try again or type your request.",
            );
        } finally {
          if (!discard) release();
        }
      };
      session.start();
      button.disabled = false;
      button.classList.add("active");
      notice.textContent = t("Listening… Tap the microphone to finish.");
      setTimeout(() => {
        if (session.state === "recording") session.stop();
      }, 28000);
    } catch {
      release();
      notice.textContent = t(
        "Microphone unavailable. Check browser permissions.",
      );
    }
  };
}
attachMic($("#mic"), query, status, $("#submit"));
const questions = [
  "What documents do I need?",
  "Where can I apply?",
  "Who is eligible?",
];
const excerptsOnly = !info.local && !info.chat;
function assistantPanel() {
  return (
    '<section class="assistant"><div class="ask-title">' +
    icon("messages-square") +
    "<strong>" +
    html(excerptsOnly ? "Search this scheme" : "Ask about this scheme") +
    "</strong><span>" +
    (excerptsOnly
      ? html("Catalogue only")
      : "Patram 1.5 · " + esc(sourceLabel(info.backend))) +
    "</span></div>" +
    (excerptsOnly
      ? "<small>" +
        html(
          "Patram chat is offline. Search the scheme record for relevant passages.",
        ) +
        "</small>"
      : "") +
    '<div class="conversation" role="log" aria-live="polite"></div>' +
    '<div class="prompts">' +
    questions.map((q) => "<button>" + html(q) + "</button>").join("") +
    "</div>" +
    '<form id="askForm"><div id="docReview" hidden><strong>' +
    html("Review text from images") +
    '</strong><div id="docList"></div><small>' +
    html(
      "Images stay on this device. Only the reviewed text goes with your question.",
    ) +
    (info.voice ? " " + html("Sarvam translates non-English text.") : "") +
    '</small><label><input type="checkbox" id="docConfirmed">' +
    html("I checked the text and removed personal details.") +
    '</label></div><div id="docStatus" role="status"></div>' +
    '<textarea id="askQuestion" dir="auto" maxlength="480" required></textarea>' +
    '<div class="ask-tools"><input type="file" multiple hidden id="docPicker" accept="image/jpeg,image/png,image/webp">' +
    '<button type="button" id="attachImages">' +
    icon("paperclip") +
    html("Attach images") +
    '</button><button type="button" id="askMic">' +
    icon("mic") +
    '</button><button type="submit">' +
    icon("send") +
    '</button></div><template id="docTemplate"><div class="doc-row"><img alt=""><div>' +
    '<textarea dir="auto" autocomplete="off" spellcheck="false" rows="2"></textarea>' +
    '<small role="status"></small></div><button type="button">×</button></div></template></form>' +
    '<div id="askNotice" role="status"></div><div class="ask-options"><small>' +
    html(
      info.voice
        ? "Leave out names and ID numbers. Sarvam AI processes recordings and text for translation."
        : "Leave out names and ID numbers.",
    ) +
    '</small><select id="askLanguage" class="input-language"></select></div></section>'
  );
}

function attachAssistant(scheme) {
  const form = $("#askForm");
  if (!form) return;
  const input = $("#askQuestion"),
    log = $(".conversation"),
    submit = form.querySelector('button[type="submit"]');
  const mic = $("#askMic"),
    notice = $("#askNotice"),
    language = $("#askLanguage");
  inputOptions(language, info.voice);
  input.placeholder = t(
    "I have proof of income and address. What else do I need?",
  );
  input.ariaLabel = t("Question about this scheme");
  const documents = attachDocuments(form, input, t);
  clearDocuments = documents.clear;
  $("#attachImages").title = t(
    "Choose up to 3 JPG, PNG or WebP images, up to 8 MB each.",
  );
  submit.title = submit.ariaLabel = t(
    excerptsOnly ? "Search this scheme" : "Ask Patram",
  );
  mic.title = mic.ariaLabel = t("Speak with Sarvam AI");
  attachMic(mic, input, notice, submit);
  const history = [];
  const examples = form.parentElement.querySelectorAll(".prompts button");
  for (const [i, sample] of examples.entries())
    sample.onclick = () => {
      if (submit.disabled) return;
      input.value = questions[i];
      input.dataset.english = input.value;
      form.requestSubmit();
    };
  input.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!submit.disabled) form.requestSubmit();
    }
  };
  function lock(on) {
    input.disabled = submit.disabled = mic.disabled = on;
    documents.lock(on);
    examples.forEach((b) => (b.disabled = on));
  }
  function scroll() {
    log.scrollTop = log.scrollHeight;
  }
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (submit.disabled) return;
    const snippets = documents.read();
    if (!snippets) return;
    const draft = input.value.trim();
    const q =
      draft || (snippets.length ? "What documents am I still missing?" : "");
    if (!q) return;
    const source =
      !draft || input.dataset.english === q ? english : language.value;
    const example = questions.indexOf(q);
    const displayQuestion =
      !draft || (example >= 0 && input.dataset.english === q) ? t(q) : q;
    notice.textContent = "";
    lock(true);
    input.value = "";
    const turn = document.createElement("div");
    turn.innerHTML =
      '<p class="question" dir="auto">' +
      (snippets.length
        ? '<span class="image-count">' +
          html("Reviewed images") +
          " · " +
          snippets.length +
          "</span>"
        : "") +
      esc(displayQuestion) +
      '</p><p class="reply">' +
      html(
        excerptsOnly
          ? "Searching the record…"
          : "Patram is checking the scheme record…",
      ) +
      "</p>";
    log.append(turn);
    scroll();
    const reply = turn.querySelector(".reply");
    try {
      const data = await api("ask", {
        id: scheme.id,
        excerptsOnly,
        language: source,
        q,
        ...(snippets.length ? { documents: snippets } : {}),
        history: history.slice(-2),
      });
      if (!form.isConnected) return;
      documents.clear();
      const passage = data.backend === "catalogue";
      if (!passage) modelState("ready");
      const original = passage ? data.sources[0]?.text : data.answer;
      reply.textContent = original || t("No information provided.");
      if (data.englishQuery) {
        const englishText = document.createElement("div");
        englishText.className = "translation";
        englishText.dir = "auto";
        englishText.textContent =
          t("English translation") + " · " + data.englishQuery;
        turn.insertBefore(englishText, reply);
      }
      if (passage && data.sources.length) {
        const heading = document.createElement("strong");
        heading.textContent =
          t(data.sources[0].title) + " · " + t("Catalogue only");
        turn.insertBefore(heading, reply);
      }
      if (locale !== english && info.voice && original) {
        localText(original)
          .then((text) => {
            if (!reply.isConnected) return;
            reply.textContent = text;
            const toggle = document.createElement("button");
            toggle.className = "original";
            toggle.textContent = t("Show original");
            toggle.onclick = () => {
              const show = reply.textContent !== original;
              reply.textContent = show ? original : text;
              toggle.textContent = t(
                show ? "Show translation" : "Show original",
              );
            };
            reply.after(toggle);
            scroll();
          })
          .catch(() => {
            notice.textContent = t(
              "Translation unavailable. Showing the original.",
            );
          });
      }
      history.push({
        question: data.englishQuery || q,
        answer: passage ? "" : original.slice(0, 2000),
      });
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent =
        t("Check source excerpts") +
        " · " +
        sourceLabel(data.backend) +
        (passage ? "" : " · " + data.seconds.toFixed(1) + " s");
      details.append(summary);
      for (const source of data.sources) {
        const button = document.createElement("button");
        button.textContent = t(source.title) + " ↓";
        button.onclick = () =>
          document
            .getElementById("section-" + source.key)
            ?.scrollIntoView({ behavior: "smooth" });
        const paragraph = document.createElement("p");
        paragraph.textContent = source.text;
        details.append(button, paragraph);
      }
      turn.append(details);
    } catch (error) {
      if (!excerptsOnly && !translationError(error)) modelState("failed");
      input.value = draft;
      reply.textContent =
        translationError(error) ||
        t(
          excerptsOnly
            ? "Search unavailable. Please try again."
            : "Patram could not answer. Check the full scheme record below.",
        );
    } finally {
      lock(false);
      scroll();
      if (form.isConnected && dialog.open) input.focus({ preventScroll: true });
    }
  };
}

for (const b of document.querySelectorAll("#ideas button"))
  b.dataset.prompt = b.textContent;
await initLocale(info.voice, () => {
  modelState();
  if (redraw) redraw();
  else browse();
});
