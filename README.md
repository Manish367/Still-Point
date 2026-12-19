# Stillpoint

A multi-account document Q&A workspace with hybrid retrieval and AI-provider
fallback. Each account has separate documents and conversations. Passwords are
stored as salted PBKDF2 hashes, and sign-in sessions use secure, HTTP-only
cookies. Questions and document chunks are sent to enabled hosted providers for
embedding, reranking, and answer generation; review provider data-use terms
before uploading private material. Gemini is tried first for answers; Groq is
tried if its key is configured and Gemini is unavailable.

## Configure Gemini

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
   Keep the key private; do not put it in frontend code or commit it.
2. In PowerShell, from this project folder, create the local environment file:

   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```

3. Open `.env` and replace `replace_with_your_key` with your key. The default
   model is `gemini-3.8-flash`; set `GEMINI_MODEL` in `.env` to another model
   available to your API key if needed. Set `GEMINI_ENABLED=false` to disable
   Gemini answer generation without removing its key. Gemini embeddings are
   controlled separately by `GEMINI_EMBEDDINGS_ENABLED`.
4. The Gemini API free tier has usage limits that can change. On the free tier,
   Google may use submitted prompts and responses to improve its products.
   Avoid sending confidential documents. Do not enable paid billing if you
   require a strict no-cost setup.

## Optional Groq fallback

1. Create a Groq API key in the Groq console and keep it private. Do not paste it
   into browser code or commit it.
2. Add the key to your local `.env` as `GROQ_API_KEY=your_key`. The default model
   is `openai/gpt-oss-120b`; set `GROQ_MODEL` if you need a different model
   available to your account.
3. Groq is used when its key is configured and Gemini answer generation fails
   or is disabled. To test Groq-only answer generation, set
   `GEMINI_ENABLED=false` in `.env` and restart the server. Gemini embeddings
   remain enabled unless `GEMINI_EMBEDDINGS_ENABLED=false` is also set. In
   Groq-answer mode, relevant passages and recent conversation turns are sent
   to Groq.
   Groq free-plan availability and rate limits can change. Review Groq's
   current terms and limits, and avoid sending confidential documents.

## Hosted retrieval providers

Stillpoint combines local BM25 keyword search with dense vector search in
Qdrant, then reranks the fused candidates. Cohere is the preferred embedding
and reranking provider when `COHERE_API_KEY` is configured. Gemini
(`gemini-embedding-001`) is also indexed as an additional dense source and can
provide retrieval when Cohere is unavailable. Gemini or Groq can provide the
reranking fallback through the configured answer-model order. If hosted
retrieval is unavailable, the app continues with BM25. Qdrant keeps provider
and embedding-model vectors in separate collections.

1. Optionally create a Cohere Trial key and add it locally as `COHERE_API_KEY`.
   Set `COHERE_EMBED_MODEL` or `COHERE_RERANK_MODEL` only if you need a
   different model available to your account.
2. The Cohere Trial API is rate-limited (currently 1,000 calls/month, with
   endpoint-specific limits) and intended for evaluation, not production or
   commercial use. Check [Cohere's current limits](https://docs.cohere.com/docs/rate-limits).
   Gemini embedding free-tier data-use terms and limits also apply. Free-tier
   terms and quotas can change.
3. Qdrant runs in persistent local mode by default under `data/qdrant`.
   `QDRANT_URL` and `QDRANT_API_KEY` can point to a separately managed Qdrant
   service. SQLite stores account records, per-account app state, and the index
   manifest.

Do not upload confidential documents unless you have reviewed the selected
providers' data-use terms. A Cohere key is optional; Gemini embeddings are used
when `GEMINI_EMBEDDINGS_ENABLED` is true and its key is configured. If both
embedding providers are enabled, chunks are sent to both and both providers'
free-tier quotas apply.

PDF imports support selectable text, password-protected files, and English OCR
for pages without selectable text. Passwords are sent only to this app in a
request header, used for that import, and not saved or sent to AI providers.
The browser allows three password attempts per import; the existing account
PDF-import quota also applies. OCR is local (Tesseract plus PDFium), not a
paid OCR API. It is limited to 20 pages requiring OCR and 30 seconds per PDF.
Docker installs Tesseract automatically. For a non-Docker local setup, install
Tesseract OCR separately and make its executable available on `PATH`.

## Run Stillpoint locally

Install the dependencies and start the app:

```powershell
python -m pip install -r requirements.txt
python server.py
```

`python server.py` starts the FastAPI app with Uvicorn. Open
<http://127.0.0.1:8765>, create an account, and sign in. Restart the server
after changing `.env`.
SQLite data is stored in `data/stillpoint.sqlite3` by default. Set
`STILLPOINT_DATABASE` to an alternate SQLite file path when you need a separate
local database.
Choose **All sources** or a specific document in the composer before asking.
The app chunks supported documents, incrementally indexes them in Qdrant, and
combines BM25 and available dense results before reranking. Questions are
restricted to the selected source when one is chosen. Answers must cite a
retrieved source marker; missing or unknown citation markers cause the app to
show a short verification message instead of unsupported passages. File-name
inventory questions are answered from account metadata without an AI request.
If hosted retrieval is unavailable, BM25 remains available. PDF text extraction
is performed by the app; the original PDF is not retained. Provider/model
diagnostics are written to the server console, not shown in the app.

Open signup is enabled. Usernames must be 3-32 letters, numbers, underscores,
or hyphens; passwords must be 12-128 characters. Sign-in sessions expire after
14 days. The initial service limits are 25 accounts, 50 documents and 512 KiB of
document text per account, 10 questions per account per UTC day, and 20
questions service-wide per UTC day. Signup and login requests are rate-limited.
There is currently no email verification, password reset, or self-service
account deletion.

Every client IP is limited to 120 requests per minute per app process, the
server accepts at most 16 concurrent requests, and PDF processing is limited to
two concurrent imports. Library updates are limited to 120 per account per
minute, and indexing runs only when that account's documents change. Request
bodies are size-checked while they are streamed, not only after buffering.
These controls reduce application-level abuse but cannot guarantee immunity
from denial-of-service attacks.

## Run with Docker

Create `.env` from `.env.example`, add the provider keys you want to use, then
start the app and Qdrant:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up --build
```

Open <http://127.0.0.1:8765>, create an account, and sign in. Docker Compose
stores SQLite state in the `stillpoint-data` volume and Qdrant vectors in the
`qdrant-data` volume; both persist across container restarts. The app port is
bound to localhost, and the Qdrant port is not published to the host.

## Deploy on Render

The [Render Blueprint](./render.yaml) creates a single Docker web service with
a persistent disk mounted at `/app/data`. SQLite and local Qdrant both write
under this path, so the disk is required to preserve accounts, documents, and
vectors across deploys. The app is designed to run as one instance; do not
enable horizontal autoscaling with this SQLite/local-Qdrant configuration.

1. Push this repository to a private or public GitHub repository. Never commit
   `.env` or provider keys.
2. In Render, create a **Blueprint** from the repository and confirm the
   `render.yaml` service. Enter provider keys as Render secret environment
   variables when prompted. The app uses embedded local Qdrant, so hosted
   `QDRANT_URL` and `QDRANT_API_KEY` are not needed.
3. The Blueprint uses Render's `0.5c-512mb` web-service plan and a 1 GB
   persistent disk. Render currently lists these at about **$7/month** and
   **$0.25/month** respectively, before taxes or other usage; check
   [current pricing](https://render.com/pricing) before creating services.
4. Open the deployed URL and create an account. Existing documents in your
   local database are not copied to the hosted service; upload them after
   signing in.

The app expects HTTPS in production and sets secure session cookies,
same-origin checks for write requests, and browser security headers. Set
`FORWARDED_ALLOW_IPS` only for known trusted proxies. The Render Blueprint sets
it to `*` because Render's web-service port is reachable through Render's
load balancer rather than directly from the public internet; do not copy this
setting to a server reachable from untrusted peers. Client IP limits use the
client address Uvicorn derives from trusted proxy headers, not a raw
user-supplied `X-Forwarded-For` value. API keys stay server-side.
Open signup is rate-limited, accounts and questions have global caps, and
per-account data is isolated in SQLite and tenant-filtered Qdrant payloads.
These safeguards are intended for a small portfolio deployment, not a
high-traffic or compliance-sensitive production service. Back up the persistent
disk and monitor provider quotas.

Render provides platform-level DDoS protection ([details](https://render.com/docs/ddos-protection)),
but no application can guarantee that it will never be attacked or taken
offline. The per-IP limiter is process-local and this SQLite/local-Qdrant
deployment must remain a single instance. Before scaling out, add a shared
rate-limit store or edge rate limiting and independently verify the host's
network protections.

PDFs remain limited to 20 MB and 500 pages. OCR handles English text on pages
without a selectable text layer; it does not guarantee accurate recognition of
poor-quality images, handwriting, or other languages. Documents are stored as
extracted text, not as the original PDF.
