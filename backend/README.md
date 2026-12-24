# Phase 5 local API

Run from the repository root with Python 3.11 and the trusted Phase 4 files.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Open [Swagger UI](http://127.0.0.1:8000/docs) for interactive request and
response schemas or [OpenAPI JSON](http://127.0.0.1:8000/openapi.json).
In a second terminal run these checks.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m backend.smoke
```

The smoke test creates one local session, likes the leading product,
checks 20 concurrent results against the similar-items route and clears
preferences. It leaves the anonymous session row. Tests use temporary SQLite
files and four small deterministic models.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| API_ARTIFACTS | artifacts | Four trusted joblib files and hybrid.json |
| API_MANIFEST | results/freeze.json | Trusted digest manifest from Phase 4 |
| API_DATABASE | backend/state/sessions.sqlite3 | Writable SQLite path |
| API_ORIGINS | http://localhost:5173,http://127.0.0.1:5173 | Comma-separated exact browser origins |

The lifespan handler checks all five hashes before deserialization and
loads the CPU engine once per worker. Keep the manifest and models read-only
and under trusted control. Joblib can execute code. Hash matching alone
cannot establish trust if the manifest is also replaced. A fresh checkout
requires the earlier local artifacts and manifest. No request trains a model.
There is no access to test rows during serving.

## Try a session

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/products?q=soap&offset=0&limit=5"
$session = Invoke-RestMethod "$base/sessions" -Method Post
$auth = @{Authorization = "Bearer $($session.session_id)"}
$product = (Invoke-RestMethod "$base/popular?k=1").items[0]
$body = @{product_id=$product.product_id; action='like'} | ConvertTo-Json
Invoke-RestMethod "$base/feedback" -Method Post -Headers $auth -ContentType application/json -Body $body
Invoke-RestMethod "$base/recommendations" -Method Post -Headers $auth -ContentType application/json -Body '{"k":5}' | ConvertTo-Json -Depth 6
Invoke-RestMethod "$base/similar/$($product.product_id)?k=5"
Invoke-RestMethod "$base/sessions/reset" -Method Post -Headers $auth
Invoke-RestMethod "$base/metrics"
```

Example JSON responses, with placeholders for private tokens and product fields.

```json
{"status":"ready"}
```
```json
{"session_id":"<keep this bearer token private>"}
```
```json
{"status":"saved"}
```
```json
{"items":[{"product_id":"<id>","title":"<title>","score":0.01639344262295082,"scores":{"popularity":1622.0},"contributions":{"popularity":0.01639344262295082},"explanations":["Popular among users."]}]}
```

## Contracts

All responses are JSON. A product contains product_id (parent product ID)
and title. Ranked responses wrap a list in items, adding raw scores per
source, normalized weighted contributions, total score and explanations.
Scores represent relative ranking evidence, not probabilities.

| Method and path | Parameters | Success |
|---|---|---|
| GET /health | None | 200 ready after startup |
| GET /products | q up to 80 characters, offset 0-100000, limit 1-50, defaults empty/0/20 | 200 total, offset, items sorted by ID, case-insensitive title or ID substring |
| GET /products/{product_id} | 1-64 letters, digits, underscores or hyphens | 200 product |
| GET /popular | k 1-10, default 10 | 200 ranked popularity |
| GET /similar/{product_id} | k 1-10 | 200 content and item CF matches, possibly empty |
| POST /sessions | No body | 201 session_id |
| POST /recommendations | Bearer, JSON object with optional integer k 1-10 | 200 personalized items |
| POST /feedback | Bearer, JSON product_id and action, integer rating 1-5 required for rating only | 200 saved |
| POST /sessions/reset | Bearer, no body | 200 reset, same token |
| GET /metrics | None | 200 per-route samples, p50_ms, p95_ms |

Use the Authorization header with Bearer followed by the session token.
Error bodies have a detail field. Missing or unknown sessions return 401,
unknown products 404, exceeding 500 distinct products per session 409,
bodies exceeding 8192 bytes 413, invalid fields or bounds 422.
The selected retrieval pool caps K at 10. Lists can be shorter.

## Session behaviour and operations

- New sessions start with popularity. A like or rating of 4-5 seeds content
  and available item CF. Unknown affinities do not count as dislikes.
  A dislike or lower rating removes that product as a seed. The last explicit
  preference wins. A view increments a counter without overriding a rating.
  All interacted products are excluded before retrieval until reset.
  Without usable matches the engine falls back to unseen popularity.
- No endpoint accepts a training user ID. Anonymous sessions have no trained
  BPR embedding. The checkpoint is loaded but session ranking skips BPR.
  The API offers no historical profile or raw feedback export.
- Session IDs use 32 random bytes. Only their SHA-256 digests are stored.
  Anyone with the bearer token controls that session. Never log or publish it.
  Reset deletes preferences, retaining the session. No automatic expiry.
- SQLite uses WAL and short transactions with a five-second busy timeout.
  Use one worker and local persistent disk. Ephemeral hosts lose sessions,
  SQLite serializes writers and separate replicas do not share state.
  Protect database files and backups. Before public use add TLS, rate limits,
  session expiry, retention controls and a shared database for multiple hosts.
  Confirm permission to expose product metadata. CORS is a browser policy.
- Two simultaneous scoring operations per worker, bounded caches for 64
  search pages and 128 similar lists, no shared personalized response cache.
  Metrics retain up to 512 timings per route template, without IDs or tokens.
  Server-Timing measures application work through response header preparation,
  excluding transport and upload buffering. Metrics reset on restart.
- On the local i5-12450H smoke run, 21 recommendation calls (one empty
  session and 20 seeded requests with four client threads) measured p50
  14.40 ms and p95 29.39 ms. This small sample is a functional benchmark.
