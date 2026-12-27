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
  if (!response.ok) throw Error();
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
  return (
    {
      local: "Local",
      hf: "Hugging Face API",
      chat: "Remote API",
      remote: "Remote API",
      catalogue: "Catalogue only",
    }[backend] || "Unknown source"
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
      ? source + " · Last request failed"
      : "Patram 1.5 · " + source;
  target.title = outcome === "configured" ? "Configured model source" : "";
  if (!info.local) return;
  clearTimeout(refreshModel);
  try {
    const data = await api("patram");
    target.className = data.status;
    target.textContent =
      "Patram 1.5 · Local " +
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
modelState();
let lastRequest;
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
      (b.closest("article") ? (on ? "Saved" : "Save") : "");
    b.title = on ? "Remove from saved" : "Save scheme";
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
  seq++;
  msg.textContent = "";
  status.textContent = "";
  grid.className = "";
  $("h2").textContent = "Browse by category";
  more.innerHTML =
    (all ? "Show fewer" : "View all categories") +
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
        title +
        "<small>" +
        info.categories[index][1] +
        " schemes</small></span>" +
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
dialog.onclose = () => audio?.pause();
$("#how").onclick = () =>
  popup(
    "<h2>How it works</h2><p>Describe your work, studies or goal in English. Select a state and district to narrow your search. Avoid sharing personal identifiers.</p><h3>How we match</h3><p>Search covers " +
      info.count.toLocaleString("en-IN") +
      " distinct schemes. State and district mentions are inferred from the text. District matches get priority alongside state and central schemes. Check the full eligibility rules before applying.</p><h3>Voice and privacy</h3><p>When enabled, Patram compares shortlisted schemes. Check its answers against the source text. " +
      (info.chat || info.backend === "remote"
        ? "Search text, location, questions, recent conversation and scheme excerpts may be sent to a remote Patram server. "
        : "") +
      "When voice is enabled, Sarvam AI receives your recording or the requested benefits text. Saved schemes stay in this browser.</p>",
  );
function label(r) {
  return r.level === "Central"
    ? "Central"
    : r.region === "Unspecified"
      ? "State unspecified"
      : esc(r.region) + " · inferred";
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
      'Listen to benefits</button><a target="_blank" rel="noopener" href="https://www.myscheme.gov.in/schemes/' +
      encodeURIComponent(r.slug) +
      '">Check on myScheme ↗</a></div><p id="notice" role="status"></p>' +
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
            v +
            "</h3><p>" +
            esc(r[k] || "No information provided.") +
            "</p>",
        )
        .join(""),
  );
  update();
  attachAssistant(r);
  const listen = $("#listen"),
    note = $("#notice");
  listen.onclick = async () => {
    if (!info.voice) {
      note.textContent =
        "Audio playback is unavailable. Read the benefits below.";
      return;
    }
    if (audio && !audio.paused) {
      audio.pause();
      listen.textContent = "Listen to benefits";
      return;
    }
    try {
      listen.disabled = true;
      listen.textContent = "Preparing audio…";
      const data = await api("tts", { id: r.id });
      if (!listen.isConnected || !dialog.open) return;
      audio = new Audio("data:audio/wav;base64," + data.audio);
      await audio.play();
      listen.textContent = "Stop audio";
      audio.onended = () => (listen.textContent = "Listen to benefits");
    } catch {
      note.textContent = "Could not play audio.";
      listen.textContent = "Retry";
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
      category,
      region: state.value,
      district: district.value,
    };
  status.textContent = "";
  grid.className = "results";
  grid.innerHTML = "";
  msg.textContent =
    !bookmarks && !category && q && (info.local || info.chat)
      ? "Patram is comparing schemes for you…"
      : "Finding schemes…";
  $("h2").textContent = bookmarks
    ? "Saved schemes"
    : category || "Suggested schemes";
  more.innerHTML = "Categories" + icon("arrow-left");
  more.onclick = () => browse();
  icons();
  $("#content").scrollIntoView({ behavior: "smooth" });
  try {
    const data = await (bookmarks
      ? api("saved", { ids: [...saved] })
      : api("search", { ...lastRequest, offset }));
    if (n !== seq) return;
    if (data.options) {
      msg.textContent =
        "Select a state above to narrow your search — " +
        data.options.join(" or ");
      return;
    }
    const ranked = data.backend && data.backend !== "catalogue";
    if (ranked || data.fallback) modelState(ranked ? "ready" : "failed");
    msg.textContent = bookmarks
      ? "Saved on this device"
      : [
          ranked ? data.mode + " · " + sourceLabel(data.backend) : data.mode,
          data.district,
          data.region,
          "Check eligibility before applying.",
        ]
          .filter(Boolean)
          .join(" · ");
    if (!bookmarks && !category && !ranked)
      $("h2").textContent = "Catalogue matches";
    if (!data.items.length)
      msg.textContent = bookmarks
        ? "Use the bookmark on a scheme to save it."
        : "No matching schemes found. Try different English keywords or broaden your location.";
    grid.innerHTML = data.items
      .map(
        (r, i) =>
          '<div class="result"><button data-save="' +
          r.id +
          '"></button><small>' +
          (ranked && i === 0
            ? '<strong class="topPick">Patram’s pick</strong> '
            : "") +
          label(r) +
          "</small><h3>" +
          esc(r.scheme_name) +
          "</h3><p>" +
          esc(r.benefits || r.details) +
          '</p><button data-open="' +
          i +
          '">View scheme ' +
          icon("arrow-right") +
          "</button></div>",
      )
      .join("");
    if (data.total > 12) {
      const pag = document.createElement("div");
      pag.className = "pages";
      for (const [label, target] of [
        ["← Previous", offset - 12],
        [
          offset + 1 + "–" + (offset + data.items.length) + " of " + data.total,
          null,
        ],
        ["Next →", offset + 12],
      ]) {
        const b = document.createElement(target === null ? "span" : "button");
        b.textContent = label;
        b.disabled = target < 0 || target >= data.total;
        if (target !== null) b.onclick = () => search(category, false, target);
        pag.append(b);
      }
      grid.append(pag);
    }
    grid
      .querySelectorAll("[data-open]")
      .forEach((b) => (b.onclick = () => detail(data.items[b.dataset.open])));
    update();
  } catch {
    if (n === seq) msg.textContent = "Search unavailable. Please try again.";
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
    if ($("h2").textContent === "Saved schemes") search("", true);
  }
});
$("#saved").onclick = () => search("", true);
$("form").onsubmit = (e) => {
  e.preventDefault();
  if (query.value.trim() || state.value) search();
  else {
    status.textContent = "Describe a need or select a state.";
    query.focus();
  }
};
query.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("form").requestSubmit();
  }
};
document.querySelectorAll("#ideas button").forEach(
  (b) =>
    (b.onclick = () => {
      query.value = b.textContent;
      search();
    }),
);
const mic = $("#mic");
mic.onclick = async () => {
  if (!info.voice) {
    status.textContent =
      "Voice input is unavailable. Please type your question.";
    return;
  }
  if (recorder?.state === "recording") {
    recorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [],
      r = (recorder = new MediaRecorder(stream));
    r.ondataavailable = (e) => chunks.push(e.data);
    r.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      mic.classList.remove("active");
      mic.disabled = true;
      status.textContent = "Transcribing…";
      try {
        query.value =
          (await api("stt", new Blob(chunks, { type: r.mimeType }))).text || "";
        status.textContent = "Review the transcript, then select Find schemes.";
      } catch {
        status.textContent =
          "Transcription failed. Try again or type your request.";
      } finally {
        mic.disabled = false;
      }
    };
    r.start();
    mic.classList.add("active");
    status.textContent = "Listening… Tap the microphone to finish.";
    setTimeout(() => {
      if (r.state === "recording") r.stop();
    }, 28000);
  } catch {
    stream?.getTracks().forEach((t) => t.stop());
    status.textContent = "Microphone unavailable. Check browser permissions.";
  }
};
browse();
function assistantPanel() {
  if (!info.local && !info.chat) return "";
  return (
    '<section class="assistant"><div class="ask-title">' +
    icon("messages-square") +
    "<strong>Ask about this scheme</strong><span>Patram 1.5 · " +
    sourceLabel(info.backend) +
    "</span></div>" +
    '<div class="conversation" role="log" aria-live="polite"></div>' +
    '<div class="prompts"><button>What documents do I need?</button><button>Where can I apply?</button><button>Who is eligible?</button></div>' +
    '<form id="askForm"><textarea maxlength="480" aria-label="Question about this scheme" placeholder="I have proof of income and address. What else do I need?" required></textarea><button aria-label="Ask Patram" title="Ask Patram">' +
    icon("send") +
    "</button></form>" +
    "<small>Describe the documents you have. Leave out names and ID numbers.</small></section>"
  );
}

function attachAssistant(scheme) {
  const form = $("#askForm");
  if (!form) return;
  const input = form.querySelector("textarea"),
    log = $(".conversation"),
    submit = form.querySelector("button");
  const history = [];
  const examples = form.parentElement.querySelectorAll(".prompts button");
  for (const sample of examples)
    sample.onclick = () => {
      input.value = sample.textContent;
      form.requestSubmit();
    };
  input.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!submit.disabled) form.requestSubmit();
    }
  };
  function lock(on) {
    input.disabled = submit.disabled = on;
    examples.forEach((b) => (b.disabled = on));
  }
  function scroll() {
    log.scrollTop = log.scrollHeight;
  }
  form.onsubmit = async (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || submit.disabled) return;
    lock(true);
    input.value = "";
    const turn = document.createElement("div");
    turn.innerHTML =
      '<p class="question">' +
      esc(q) +
      '</p><p class="reply">Patram is checking the scheme record…</p>';
    log.append(turn);
    scroll();
    const reply = turn.querySelector(".reply");
    try {
      const data = await api("ask", {
        id: scheme.id,
        q,
        history: history.slice(-2),
      });
      if (!form.isConnected) return;
      modelState("ready");
      reply.textContent = data.answer;
      history.push({ question: q, answer: data.answer.slice(0, 2000) });
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent =
        "Check source excerpts · " +
        sourceLabel(data.backend) +
        " · " +
        data.seconds.toFixed(1) +
        " s";
      details.append(summary);
      for (const source of data.sources) {
        const button = document.createElement("button");
        button.textContent = source.title + " ↓";
        button.onclick = () =>
          document
            .getElementById("section-" + source.key)
            ?.scrollIntoView({ behavior: "smooth" });
        const paragraph = document.createElement("p");
        paragraph.textContent = source.text;
        details.append(button, paragraph);
      }
      turn.append(details);
    } catch {
      modelState("failed");
      input.value = q;
      reply.textContent =
        "Patram could not answer this time. Try a shorter question or check the full scheme record below.";
    } finally {
      lock(false);
      scroll();
      if (form.isConnected && dialog.open) input.focus({ preventScroll: true });
    }
  };
}
