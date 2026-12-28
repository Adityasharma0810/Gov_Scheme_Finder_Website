# Deploy SchemeSetu from this project

Run commands from the folder containing `package.json`. The local site starts with `npm start`. For catalogue search, deploy this repository directly on Vercel. Render can host the API separately. A protected Hugging Face Inference Endpoint runs the model when your computer is off.

## Vercel quick start

Import the repository root with framework **Other**. Use [vercel.json](vercel.json) for the build command and output directory. Leave `API_ORIGIN` unset to run the built-in API. The build validates the catalogue and district inputs. Vercel bundles `data/**` with [api/schemes.js](api/schemes.js), and routes the site's API requests to that function. The homepage and icons are static files.

Open `/healthz` and `/info`, then search for **PM Kisan**. Catalogue search works without credentials. For a hosted model, complete steps 1 and 2 and add the three Patram settings on Vercel. Add `SARVAM_API_KEY` there for speech and translation. Redeploy after updating environment variables. If using a separate Render API, put those secrets only on Render instead.

## 1. Prepare and upload your model

Use the existing Python environment and extracted checkpoint. This first command validates the upload list locally and makes no network requests.

```powershell
.\.venv\Scripts\python.exe upload_patram.py
```

Sign in with a [Hugging Face token](https://huggingface.co/settings/tokens) with permission to create and write your own private model repository. Enter the token at the login prompt. Replace YOUR_USERNAME below with your Hugging Face username.

```powershell
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe upload_patram.py --upload YOUR_USERNAME/Patram15-HQQ-3bit
```

The [uploader](upload_patram.py) creates a private model repository or updates an existing SchemeSetu model repository. It sends the seven weight files, tokenizer, configuration, license, notices, inference code and [custom handler](hf_endpoint/handler.py). It skips the ZIPs, local credentials and scheme data. Expect about 6.94 GiB of uploads. The upload alone does not start compute.

## 2. Start a protected inference endpoint

1. Review [Hugging Face endpoint pricing](https://huggingface.co/docs/inference-endpoints/pricing) before starting a paid service. Check account and billing requirements.
2. Open [Inference Endpoints](https://endpoints.huggingface.co/) and create a dedicated endpoint for your newly uploaded repository. Select a GPU with sufficient system memory and the [Inference Toolkit](https://huggingface.co/docs/inference-endpoints/main/engines/toolkit) engine. Confirm the task is Custom and the logs show that the handler loaded.
3. Choose [Protected access](https://huggingface.co/docs/inference-endpoints/security) so Render can reach it over HTTPS with a bearer token. Copy the endpoint URL exactly as provided. The custom handler accepts POST requests directly at this URL.
4. Create a separate fine-grained token allowed to call your endpoint. Keep the model upload token off the website and Render. If you enable scale-to-zero, expect a delay on the first call after inactivity. The API times out after 90 seconds.

To test the hosted model with the local website, set the following three values in your local ignored `.env` and restart the app. To switch back to the installed GPU checkpoint, set `PATRAM_BACKEND=auto` and restart. Keep the model URL and key paired.

```dotenv
PATRAM_BACKEND=hf
PATRAM_URL=https://YOUR-ENDPOINT.endpoints.huggingface.cloud
PATRAM_KEY=YOUR_ENDPOINT_CALL_TOKEN
```

## 3. Publish the application source

Before pushing, run `npm test` and `npm run build:web`. The project needs the three tracked files in `data/`, including the district CSV. Keep `.env`, virtual environments, model weight shards and split archives out of Git. Push the application commits to the production branch linked to Vercel.

## 4. Connect a separate Render API to Vercel

1. In [Render](https://dashboard.render.com/), create a Blueprint from the repository using [render.yaml](render.yaml). For a manual [web service](https://render.com/docs/web-services), select Node 24, build with `npm ci --omit=dev`, start with `node server.js` and set the health path to `/healthz`. Leave Render's port and hostname variables in place.
2. On Render, set the three Hugging Face values from step 2. Add `SARVAM_API_KEY` for speech and translation. Copy the service's HTTPS origin. Visit `/healthz` to check that the web process is running. It does not test model inference.
3. [Import the same repository into Vercel](https://vercel.com/new) with framework **Other** and repository root. Set `API_ORIGIN` to the Render origin, for example `https://schemesetu-api.onrender.com`. Use your service's actual address. [vercel.json](vercel.json) builds the frontend with `node build-web.mjs` into `dist`. This public build needs no tokens. [Vercel build settings](https://vercel.com/docs/builds/configure-a-build)
4. On Render set `FRONTEND_ORIGIN` to the stable Vercel production origin, such as `https://schemesetu.vercel.app`. Redeploy Render. The API permits one configured Vercel origin and its own Render origin. A preview link or custom domain requires a matching setting. Rebuild Vercel if the Render origin changes.

## 5. Check the source shown to visitors

The header displays the configured model source. Local mode also reports loading, CPU or GPU. A blue API badge shows configuration. Green indicates a successful response. A failed request displays a warning. Search for **PM Kisan** and check the source next to the results. Open the scheme and ask which documents are missing after providing Aadhaar and a savings bank account. Expand the answer's source excerpts. The source shown there identifies the actual answer provider.

Category browsing and bookmarks use the catalogue. If ranking fails, the page labels the results as catalogue matches and removes the model pick. A failed answer stays unanswered. A 403 from Render usually indicates an origin mismatch. For model failures, check the endpoint logs, token permissions and URL. Never append `/v1/chat/completions` to the Hugging Face custom handler URL.

## Other ways to run the model

For a compatible authenticated chat-completions service, use `PATRAM_BACKEND=chat`, its full HTTPS completions URL, `PATRAM_KEY` and the provider's `PATRAM_MODEL`. The UI labels this mode Remote API. For a PC-hosted demo, [patram-bridge.mjs](patram-bridge.mjs) can serve the local model on loopback port 8000. Stop the other GPU worker first. Set a random `PATRAM_BRIDGE_KEY` of at least 32 characters in the shell and start `npm run patram:bridge`. Expose only this authenticated bridge through a secure HTTPS tunnel, use its `/v1/chat/completions` path and supply the matching key to Render. Keep the PC awake during the demo.

## Usage and privacy

The hosted demo limits each Render process to 120 POSTs, 20 model calls, 45 translation requests and 10 speech calls per minute across all users. Origin checks and shared counters do not authenticate users. Add access controls, individual quotas and spending alerts before broad public use. Hosted inference sends search text, location, scheme excerpts and relevant follow-up questions to the provider. Sarvam receives recordings, requests in automatic or translated input mode and text for localized display. Avoid personal identifiers.

### Verify multilingual search

Keep `SARVAM_API_KEY` on the server that handles `/search`, `/ask`, `/translate`, `/stt` and `/tts`. Never put the key into the browser build. Check that `GET /info` shows `voice: true` and that the model badge shows the intended backend. Select Hindi from the website menu and refresh. Search for `पीएम किसान`, open the scheme and type `आणखी कोणती कागदपत्रे हवीत?` with Marathi selected for the question. Check the English translation and expand the original source excerpt. Test both microphone buttons over HTTPS. Scheme questions require a Patram backend.
