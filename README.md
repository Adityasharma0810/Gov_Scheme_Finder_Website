# SchemeSetu

SchemeSetu helps people find Indian government schemes and understand how to apply. Type or speak a request, choose a state and district, or browse by category. Open any scheme to ask **what documents are missing, where to apply, or which eligibility rule applies**. You can [attach document images](#attach-document-images), review the text and compare your paperwork with the scheme record. Each Patram answer includes the catalogue excerpts it used.

Aditya Sharma quantised **Patram 1.5 7B to 3-bit HQQ** to run the text reader on a laptop with a 6 GB GPU. The decoder runs on the GPU and large vocabulary tables stay in system RAM. The header shows whether the reader is local, hosted on Hugging Face, connected to another API or unavailable.

The catalogue contains **3,397 distinct records** across **15 categories**. The location directory covers **790 districts** in **36 states and union territories**.

> SchemeSetu is an independent discovery tool. The catalogue is a snapshot. Confirm current rules, deadlines and application links with the issuing department before applying. Describe documents by name and leave out ID numbers, bank details and other personal information.

[Quick start](#quick-start) · [Document images](#attach-document-images) · [Fresh installation](#fresh-installation) · [How search works](#how-search-works) · [Configuration](#configuration) · [Data](#catalogue-and-geography) · [API](#local-http-api) · [Evaluation](#evaluation) · [Troubleshooting](#troubleshooting)

**Track 4 submission** — [30 target documents and question index](evaluation/README.md#document-index) · [Speed and cost report](evaluation/track4-report.pdf) · [Per-question results](evaluation/results.csv) · [Presentation](Presentation/SchemeSetu%20-%20Built%20for%20Bharat%20-%20Final.pptx)

For the hosted site, follow the [Vercel, Render and Hugging Face deployment guide](DEPLOY.md). You can use the same project folder for both local and hosted use.

## Quick start

If the dependencies and checkpoint are already installed, start the server from the project folder in PowerShell.

```powershell
npm start
```

Open [SchemeSetu](http://127.0.0.1:3101). Keep the terminal open. The Node server starts the local Python worker when it finds the checkpoint. [Model status](http://127.0.0.1:3101/patram) changes from `starting` to `ready`. On the configured RTX 4050, expect `device: "cuda"` and `accelerated: true`. Press **Ctrl+C** in the terminal to stop the server and release the model.

### Try a search and a follow-up

Use the language menu at the top of the page to change the website. The browser remembers your choice. The input selectors beside the search and chat boxes work independently. With Sarvam enabled you can leave them on **Auto-detect** or choose a specific language.

For example, choose Maharashtra and Pune, then type *मैं पुणे में किसान हूँ। पीएम किसान योजना से आय सहायता कैसे मिल सकती है?* Open PM-KISAN and ask in Marathi, *माझ्याकडे आधार कार्ड आणि बचत बँक खाते आहे. मला आणखी काय हवे आहे?* The answer should identify landholding papers. Compare the English translation with your question, then open the source to check the answer. You can also try this in English.

1. Search for **PM-KISAN** and open **Pradhan Mantri Kisan Samman Nidhi** with **View scheme**.
2. Under **Ask about this scheme**, enter *I have Aadhaar and a savings bank account. Which other listed document do I need?* The supplied record lists **landholding papers**.
3. Expand **Check source excerpts** to compare the answer with the record. Use the section links to read the full text.
4. Ask *Where can I apply?* or use **Check on myScheme** to open the external listing. Save the scheme with the bookmark icon.

For a location-based search, try *I am a farmer in Pune and need help with irrigation*. The app resolves Pune to Maharashtra. For *Scholarship in Bilaspur*, it asks you to choose between Chhattisgarh and Himachal Pradesh.

You can also open any scheme directly from a category or **Saved**. Each newly opened panel starts a fresh conversation. Bookmarks stay in the current browser profile.

### Attach document images

1. Open a scheme from search, a category or your bookmarks. In **Ask about this scheme**, choose **Attach images** or paste an image into the question box. You can select up to **three JPG, PNG or WebP images**, each up to **8 MiB**. Crop photos to the document title or checklist first.
2. Wait for the browser to read the images. It uses [Tesseract.js](https://github.com/naptha/tesseract.js) with English, Hindi and Marathi language data. Clear printed text works best. Correct mistakes in each preview and keep only the relevant words, up to **160 characters per image**. Use **×** to remove an image.
3. Remove names, addresses, phone numbers, ID numbers and bank details. Tick the review box. Editing a snippet requires another review. The app catches some likely identifiers, but it cannot find every personal detail.
4. Type or speak a question and press **Send**. With a reviewed attachment and a blank question, the app asks *What documents am I still missing?* Expand **Check source excerpts** to verify the answer.

**Example.** In a local PM-KISAN check, an image of a sample checklist contained *Aadhaar Card* and *Savings Bank Account*. After review, the 3-bit Patram reader compared those words with the record and answered *Landholding papers*. This feature helps check a list of requirements. It cannot confirm a document's authenticity or approve an application.

**What leaves the device.** The browser reads each photo locally and does not send its pixels or filename. It sends the reviewed snippets with your question. Sarvam handles translation when needed, including text in Indian scripts. A configured hosted model receives the reviewed content. With local Patram and English input, the document comparison runs on your machine. The browser clears attachments after a successful reply or when you close the scheme. It does not save photos in bookmarks or include the attachment list in later turns. An answer may repeat some words from a snippet.

**Catalogue mode.** When Patram chat is offline, **Search this scheme** accepts the same images and shows relevant source passages. You can compare the list yourself. Connect the local or hosted reader for a generated answer.

**Upgrading an existing installation.** Run `npm ci` once after pulling the update, then restart with `npm start`. The first attachment loads the OCR worker and language files from the site. The static frontend includes them in `dist/ocr` after `npm run build:web`. No separate OCR service key is needed.

## Fresh installation

Run these PowerShell commands from the project root. We tested on Windows with Node.js 26.13.1, Python 3.12.16, an RTX 4050 Laptop GPU with 6 GB VRAM, and 24 GB of system RAM.

### 1. Start with the catalogue

Use Node.js 22.9 or later with npm. The generated JSON files are already in [data/](data/).

```powershell
npm ci
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
npm test
npm start
```

Category browsing, search, scheme details and bookmarks work without model weights. With the default configuration and no local checkpoint, a text search tries the Patram endpoint on localhost and falls back to indexed results if it cannot connect. The **Ask about this scheme** panel requires the local checkpoint.

### 2. Install the local Patram runtime

Stop the server before changing the environment. For an NVIDIA machine, install the CUDA build of PyTorch first.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-patram.txt
.\.venv\Scripts\python.exe test_patram_runtime.py
```

For CPU-only use, skip the CUDA wheel command and install [requirements-patram.txt](requirements-patram.txt). CPU inference can take considerably longer. The runtime test checks the 3-bit math on small tensors and skips the GPU check if CUDA is unavailable. It does not need the checkpoint.

### 3. Install the 3-bit checkpoint

The local runner expects the **Patram 1.5-7B HQQ 3-bit Safetensors export**, with group size 64 and axis 1. Git tracks the checkpoint configuration and tokenizer under `models/Patram15-HQQ-3bit/`. The seven large weight shards and ZIP archives are distributed separately. A benchmark report ZIP contains results only. The original Hugging Face weights and GGUF files have different layouts.

Extract the model ZIP **into `models/`**. Check that the archive did not add another parent directory. The supplied export has seven weight shards totalling about 6.93 GiB.

```text
models/
├── Patram15-HQQ-3bit/
│   ├── config.json
│   ├── generation_config.json
│   ├── tokenizer.json
│   ├── model.safetensors.index.json
│   └── model-00001-of-00007.safetensors … model-00007-of-00007.safetensors
└── benchmark/
    └── settings.json
```

Keep the other files from the archive. The website uses the model folder. The standalone evaluation also reads `benchmark/settings.json`.

```powershell
Test-Path .\models\Patram15-HQQ-3bit\model.safetensors.index.json
(Get-ChildItem .\models\Patram15-HQQ-3bit\*.safetensors).Count
npm start
```

With the checkpoint installed, local text inference runs without a Hugging Face token, Colab session or external inference server.

<details>
<summary>Build the checkpoint in Colab if you do not have the export</summary>

1. Obtain access to [BharatGen's Patram 1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B) with the account that owns your [Hugging Face read token](https://huggingface.co/settings/tokens).
2. Upload [Patram_Colab_T4_v2.ipynb](Patram_Colab_T4_v2.ipynb) to a GPU runtime. Add `HF_TOKEN` in Colab Secrets and grant notebook access. The notebook downloads the original model and runs the publisher's custom model code at a pinned revision.
3. Enable `RUN_3_BIT`. To test just the 3-bit model, disable the other bit settings and the reference run. Keep `EXPORT` set to `"off"` for the benchmark.
4. After the 3-bit run passes all eight checks, append the contents of [Export_Patram_3bit.py](Export_Patram_3bit.py) as a Colab cell. It saves, reloads and checks the export. It also packages the benchmark settings used by the local evaluation.
5. If saving stops at the processor's missing `audio_tokenizer` attribute **after the shards were written**, keep the runtime connected. Run [Patram_Recovery_to_Drive.py](Patram_Recovery_to_Drive.py) in a new cell. It restores processor files, verifies the checkpoint and uploads the ZIP to **My Drive / SchemeSetu** after authorization. If a complete ZIP already exists, set `ZIP_PATH` to its Colab path and use [Patram_Drive_Upload.py](Patram_Drive_Upload.py) alone.

The earlier [Colab notebook](Patram_Colab.ipynb) is retained for reference. Use the T4 revision for the FP16 compatibility fixes. Keep the model license and notices with the export.

</details>

## How search works

```mermaid
flowchart TD
    Voice[Microphone] -->|Sarvam translation| Query[English query]
    Typed[Typed request] -->|Sarvam translation| Query
    English[English text] --> Query
    Query --> Route[Resolve state and district]
    Route --> Model[Local Patram 1.5]
    Model -->|Select one| Results[Suggested schemes]
    Results --> Record[Open a scheme]
    Browse[Categories and bookmarks] --> Record
    Ask[Spoken or typed follow-up] -->|Sarvam translation| Context
    Photo[Attach document images] --> OCR[Browser reads the images]
    OCR --> Review[Review text and remove personal details]
    Review -->|Confirmed text| Context
    Record --> Context[Question and selected record excerpts]
    Context --> Answer[Patram answer with source excerpts]
```

1. **Resolve location.** [geo.js](geo.js) validates district and state pairs. An explicit state takes priority. A unique district can supply a missing state. Ambiguous matches return state choices.
2. **Retrieve records.** [search.js](search.js) looks up matching terms in an inverted index. An exact normalized title or slug gets priority. Titles and tags carry more weight than descriptions. Less common terms contribute more. A state filter keeps central schemes and matching state schemes. Matching district mentions double the score.
3. **Choose a suggestion.** [scheme-assistant.js](scheme-assistant.js) gives local Patram up to six records. It validates the returned option number and places that record first. Up to four more matches follow in index order. If the model fails or returns an invalid option, the site labels the results **Catalogue matches**.
4. **Answer a question.** The assistant picks up to three excerpts from the open record and uses up to two earlier exchanges. Longer sections may be shortened. The interface shows the excerpts separately from the generated answer. A missing detail in an excerpt can still appear in the full record.

### How the model fits on the laptop

[patram_runtime.py](patram_runtime.py) reads the checkpoint's tokenizer, configuration and packed tensors directly. [The browser](public/documents.js) extracts text from attached images before submission. Patram reads the selected scheme excerpts and the reviewed text. The local worker leaves the vision and video components unloaded.

The token embeddings and vocabulary output matrix stay in system RAM. CUDA runs the 32 decoder blocks. [patram_hqq.cu](patram_hqq.cu) unpacks 3-bit projections and combines unpacking with matrix-vector multiplication during token generation. If the custom kernels cannot load, the worker uses PyTorch operations.

[local-patram.js](local-patram.js) keeps one worker alive. It processes one request at a time and queues up to three more. The combined prompt and generation budget is 1,280 tokens. Scheme answers reserve up to 112 tokens.

## Configuration

Use [.env.example](.env.example) as a template. After changing `.env`, stop the server and run `npm start` again. Keep tokens and keys out of source control.

| Setting | Default | Purpose |
| --- | --- | --- |
| `PORT` | `3101` | Local HTTP port. The browser test scripts assume 3101. |
| `PATRAM_BACKEND` | `auto` | Uses installed local weights outside Render. Use `hf` for the Hugging Face handler, `chat` for a chat-completions service or `remote` for image-based ranking alone. |
| `PATRAM_PYTHON` | Python in `.venv` | Override the worker's interpreter path. |
| `PATRAM_CPU` | Unset | Set to `1` to force CPU inference. |
| `PATRAM_EAGER` | Unset | Set to `1` to bypass the custom CUDA kernels. |
| `PATRAM_URL` | Local port 8000 for image ranking | In `hf` mode use the exact protected endpoint URL. In `chat` mode use the full HTTPS chat-completions URL. |
| `PATRAM_MODEL` | `bharatgenai/Patram1.5-7B` | Model ID accepted by the remote endpoint. |
| `PATRAM_KEY` | Unset | Server-side bearer token required for `hf` and `chat`. |
| `FRONTEND_ORIGIN` | Unset | On Render, the exact Vercel production origin allowed to call the API. |
| `API_ORIGIN` | Unset | Vercel uses its bundled API by default. Set this at build time to use a separate Render service. |
| `SARVAM_API_KEY` | Unset | Server key for translating typed requests, website content, answers and speech. Also enables English benefits playback. |

**Hosted Patram.** Both `hf` and `chat` support ranking and questions about a selected scheme. They send text prompts containing the shortlisted records or selected excerpts. The older `remote` mode accepts an image of up to eight records and supports ranking alone. If a model request fails, search falls back to the catalogue.

### Languages and speech

Set `SARVAM_API_KEY` in the server environment and restart. The [language list](public/languages.js) offers English and 22 Indian languages for [Sarvam text translation](https://docs.sarvam.ai/api-reference/text/translate-text). [Automatic detection](https://docs.sarvam.ai/api-reference/text/identify-language) covers fewer languages. Choose the input language manually for short or transliterated queries, or if the English translation is wrong. Speech coverage depends on [Saaras](https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe).

* The website includes English, Hindi and Marathi labels. Other language packs load on demand and stay in the browser tab. With a key, results, scheme sections and answers are translated into the website language. **Show original** restores the English version. Source excerpts stay in English for verification.
* Both microphones record for up to 28 seconds. Review the English transcript before sending it. **Listen to benefits** sends the scheme name and benefits, up to 1,200 characters combined, to [Bulbul](https://docs.sarvam.ai/api-reference-docs/text-to-speech/convert) for English playback.
* With no key, use English for requests. The three built-in interfaces remain available. Generated answers require a local or hosted Patram reader. If chat is unconfigured, **Search this scheme** shows matching catalogue passages for a typed or spoken query. This mode is labelled **Catalogue only**.
* Auto-detection, non-English input, translated content and recordings use Sarvam. Select English for both the interface and input to avoid text translation requests. Do not enter identifiers or upload sensitive papers.

**Privacy.** Local inference stays on the machine. Hosted inference sends the query, location or question, relevant excerpts and up to two previous exchanges to the configured model service. Bookmarks stay in browser storage. The local server listens on `127.0.0.1`. On Render it accepts the configured frontend over HTTPS. The demo has shared rate limits and no user accounts.

## Catalogue and geography

| File | Role |
| --- | --- |
| [gov_scheme_data.csv](gov_scheme_data.csv) | Original snapshot of 3,400 rows. Includes the scheme name, slug, details, benefits, eligibility, application instructions, documents, level, categories and tags. |
| [data/schemes.json](data/schemes.json) | All rows in source order. The empty column heading becomes `unnamed`. |
| [data/graph.json](data/graph.json) | 3,397 nodes with indexes by term, category, level, tag, inferred region and district mention. Three duplicate rows point to existing nodes. |
| [District directory](data/districts.08Dec2026.csv) | State and district names and codes from the [8 December 2026 mirror snapshot](https://github.com/ramSeraph/opendata/releases/download/lgd-latest/districts.08Dec2026.csv.7z) of the [Local Government Directory](https://lgdirectory.gov.in/). |

**Location limits.** The scheme CSV has no dedicated state or district field. [build.js](build.js) infers coverage from scheme names, eligibility and descriptions. Locations mentioned in exclusions or office addresses can produce incorrect matches. A state filter excludes the 50 state records with unknown coverage. To broaden the search, clear the selectors and remove place names from the query.

### Refresh the catalogue

1. Keep the original CSV headers, including the blank column. For district updates, point [geo.js](geo.js) at the new file and check state names against [terms.js](terms.js).
2. Stop the server and run the following commands. The build replaces both generated JSON files.

```powershell
npm run build
npm test
```

3. Review changed counts, district mappings and sample IDs before updating test expectations. Restart with `npm start`.

IDs are zero-based CSV row positions. Each distinct record uses its first occurrence. Reordering or deleting rows can change what a saved bookmark opens.

## Local HTTP API

[server.js](server.js) serves the browser app in [public/](public/) and the endpoints below. Send JSON for POST requests except `/stt`. The server limits request bodies to 4,000,000 bytes.

Both `/search` and `/ask` accept `language`, which defaults to `auto`. Pass `en-IN` for an English transcript or a supported code such as `hi-IN` for explicit translation. If the text changes, the response includes `englishQuery`. Store that question and the original English answer in the next request's history. A translation failure returns a message to retry with a language choice. The server rejects an overlong translation instead of truncating it.

| Endpoint | Request and response |
| --- | --- |
| `GET /info` | States, districts, category counts, record count and feature flags. |
| `GET /healthz` | API process health, independent of the model. |
| `GET /patram` | Local worker status or hosted backend configuration. Verify hosted inference with a real search and question. |
| `POST /search` | Optional `q` (up to 600 characters), `region`, `district`, `category` and `offset`. Returns `items` and `total`, or `options` for an ambiguous location. Catalogue pages contain up to 12 results. |
| `POST /ask` | Scheme `id`, question `q` (up to 480 characters), optional `documents` (up to three reviewed text strings, 160 characters each) and optional `history` of up to two `{question, answer}` pairs. The client sends text only. Returns the answer, source excerpts and generation time. If no reader is configured, `excerptsOnly: true` allows a catalogue response with sources and no generated answer. |
| `POST /saved` | An `ids` array. Returns the corresponding catalogue records. The browser stores the bookmarks. |
| `POST /stt` | Raw microphone audio with its media type. Returns English `text`. |
| `POST /translate` | English `text` of up to 2,000 characters and a supported `target` code such as `mr-IN`. Returns translated `text`. |
| `POST /tts` | Scheme `id`. Returns base64-encoded `audio` for the scheme name and benefits. |

Run this example in a second PowerShell window while the local model is ready. It uses the ID returned by the search.

```powershell
$base = 'http://127.0.0.1:3101'
$body = @{ q = 'PM-KISAN' } | ConvertTo-Json
$results = Invoke-RestMethod -Method Post -Uri "$base/search" -ContentType 'application/json' -Body $body
$scheme = $results.items | Where-Object slug -eq 'pm-kisan' | Select-Object -First 1
if ($null -eq $scheme) { throw 'PM-KISAN was not found in the results.' }

$question = @{
    id = $scheme.id
    q = 'I have Aadhaar and a savings bank account. Which other document do I need?'
} | ConvertTo-Json
$reply = Invoke-RestMethod -Method Post -Uri "$base/ask" -ContentType 'application/json' -Body $question
$reply.answer
$reply.sources | Format-List title, text
```

## Evaluation

### 30 scheme briefs

Open the [30 individual PDFs](evaluation/documents/), the [original 30-page PDF](evaluation/briefs.pdf) or the [question index](evaluation/README.md#document-index). Each brief contains the passages selected from one distinct catalogue record. These are project-generated English text excerpts. We tested the same 30 documents in both runs.

**SchemeSetu passed 30/30 checks** on the selected text PDFs. After revising the benefits prompt, Patram matched 29 expected facts directly. The app's unit check applied to the saved answers restored “crore” to the bare value “2.00” on page 12. The question specified the scale and the source confirmed the amount. The [per-question evidence](evaluation/scheme-checks.json) includes the original and displayed answers, scoring patterns and timings.

| Field | Patram output | SchemeSetu answer |
| --- | ---: | ---: |
| Required documents | 10/10 | 10/10 |
| Benefits | 9/10 | 10/10 |
| Application steps | 10/10 | 10/10 |
| Total | 29/30 | 30/30 |

This regression check reuses the same 30 questions. It measures whether each answer contains the expected fact. It excludes ranking, translations, scanned pages and eligibility decisions.

### Speed and cost per 1,000 pages

The local 3-bit reader ran on an NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM and 24 GB system RAM. Each run used one warm-up question and batch size one. Both produced the same raw answers and peaked at 3,440 MiB of GPU tensor allocation.

| Input | Total | Pages/min | Median response | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Combined PDF, as shown in the presentation | 123.03 s | 14.63 | 3.51 s | 8.52 s |
| 30 individual PDFs with GPU energy logging | 78.52 s | 22.92 | 2.25 s | 5.52 s |

These are two observations under local conditions. Timing includes PDF text extraction and model generation. It excludes startup, network calls and the later answer formatting check.

- **GPU electricity** — The [NVIDIA counter](evaluation/energy-run.json) measured 1.1358 Wh over the 30 individual PDFs. At an assumed ₹10/kWh, this scales to **₹0.38 per 1,000 pages** for GPU electricity alone.
- **Shared laptop** — At 50 pages per working day, the estimated cost of the laptop and electricity is **₹1,760 per 1,000 pages**. This includes power and excludes staffing, connectivity, maintenance, speech, translation and hosting.

See [assumptions and calculations](evaluation/README.md#two-cost-questions), [machine-readable measurements](evaluation/measurements.json) and [reproduction instructions](evaluation/README.md#verify-or-repeat).

### Public reading benchmark

On a separate [50-question sample](evaluation/squad-sample.csv) from the SQuAD 1.1 development set, the 3-bit reader scored **43/50 exact matches (86%)** and **90.33% mean token F1**. See the [sampling method, licence and quantisation results](evaluation/README.md#public-benchmark-and-quantisation).

### Separate eight-question checks

The [saved local run](local-evaluation.json) used the 3-bit checkpoint on an NVIDIA GeForce RTX 4050 Laptop GPU with CUDA kernels enabled.

| Measurement | Local text run |
| --- | ---: |
| Expected answers matched | 8 of 8 |
| Median generation time | 2.47 s |
| Idle GPU tensor allocation | 2,918 MiB |
| Peak GPU tensor allocation | 3,235 MiB |
| Peak GPU memory reserved by PyTorch | 3,488 MiB |

The checks cover missing documents, benefit amounts, application channels, residence rules, application steps, scheme selection and an unspecified deadline. They match expected patterns in eight short answers. They cannot establish overall accuracy or guarantee eligibility. Timing excludes startup and browser overhead. GPU figures exclude system RAM and other processes.

The [Colab comparison](Patram_Evaluation.html) tested 1-, 2-, 3- and 4-bit configurations using **rendered document images** on a Tesla T4. Its memory estimates and deployment advice apply to that image-based experiment. The later laptop run used **catalogue text** and kept the vocabulary tables in RAM.

### Run the checks

| Command | What it checks |
| --- | --- |
| `npm test` | Data coverage, district routing, aliases, candidate validation, source selection and mocked model and speech requests. |
| `.\.venv\Scripts\python.exe test_patram_runtime.py` | CPU and, when available, CUDA projection math against a reference. |
| `node patram-smoke.js` | With Chrome and the site running on port 3101, tests real PM-KISAN ranking, a document question, mobile layout and a fresh conversation from a category. |
| `node document-smoke.js` | Starts a temporary local server and uses Chrome at phone width to test image recognition, review, removal, privacy checks, catalogue lookup and cleanup. Uses a sample image and requires no model or API key. |
| `node preview.js` | With Chrome and the site running, exercises location filtering, bookmarks and pagination. Writes desktop and mobile screenshots. |
| `.\.venv\Scripts\python.exe evaluate_local.py` | Runs the eight text checks and overwrites `local-evaluation.json`. Stop the site first so two workers do not compete for GPU memory. |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Startup reports a missing JSON file | Run `npm run build` from the project root with both CSV inputs present. |
| Only source passages appear | For generated answers, check `GET /info` for `local: true` or `chat: true`. Verify the checkpoint path or hosted backend settings. Restart the server. |
| Model stays offline | For local use, inspect the Python error and check `PATRAM_PYTHON` and the seven shards. For hosted use, check the endpoint status, URL and token permissions. |
| GPU is idle or responses are slow | Check `device` and `accelerated` in `GET /patram`. The configured laptop loads PyTorch from `.cuda/` before `.venv/`. Check for CPU or eager overrides and rerun the runtime test. |
| CUDA runs out of memory | Stop duplicate workers and GPU-heavy apps. For a slower CPU run, set `PATRAM_CPU=1` in `.env` and restart. |
| Question fails or returns an incomplete answer | Ask one short question, then expand the source excerpts and check the full scheme. The worker has a token limit and a short queue. |
| A photo produces unreadable text | Crop to a clear, upright heading. Enter the document name manually if needed. If translation is unavailable, edit the snippet into English. Check that `/ocr/` assets load from the frontend. |
| Voice is unavailable | Check the Sarvam key, restart the server and allow microphone access. The automated speech tests use mock responses. |

## Credits

The model is [Patram 1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B) by BharatGen Technology Foundation. The local checkpoint retains its model license and notices. Scheme information comes from the supplied CSV. The app constructs [myScheme](https://www.myscheme.gov.in/) links from the catalogue slugs.

