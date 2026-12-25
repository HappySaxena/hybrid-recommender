# Deployment handoff

## Public demo

[GitHub Pages](https://happysaxena.github.io/hybrid-recommender/) serves the React interface with a fictional catalogue and browser ranking. The offline evaluation applies only to the separate trained models. The Pages build disables public directory copying to exclude local data shards. It imports the two tracked design images through CSS.

The Pages workflow publishes on frontend changes to master. Run `node frontend/check-pages.mjs` with frontend dependencies and Edge installed to verify the live feed, persistence, category navigation and insights. These checks passed on 25 December 2026.

## Full application

**Verified locally only.** The target is one free Render web service.
The Blueprint passed local validation against the [Render JSON schema](https://render.com/schema/render.yaml.json).
Check the [latest GitHub Actions run](https://github.com/HappySaxena/hybrid-recommender/actions/workflows/checks.yml) before release.

## Release gates

1. Obtain authorization for the displayed product metadata, external image
   links, model derivatives and intended public use. The [official project](https://amazon-reviews-2023.github.io/)
   and [dataset card](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
   describe research access but did not establish redistribution permission
   during review. Keep this release local until cleared. A private archive
   still produces **public catalogue and display endpoints** when deployed.
2. Use storage approved for these data. Git exclusions do not disable OneDrive
   sync. Move the working copy to an authorized private location if needed.
   Store only the final export in a private object store that you control.
   Do not publish raw reviews, historical user IDs, joblib files, SQLite state
   or tokens. Keep signed URLs out of logs and source control.
3. Confirm free instance availability and review retention. The production
   worker allows 600 API calls and 30 new sessions per rolling minute across
   all visitors. At 2,000 stored sessions, creation returns 503. Sessions
   expire 24 hours after creation. Cleanup runs at startup and every 15
   minutes while running. Browser history can persist longer. Requests are
   limited to 8 KiB and sessions to 500 distinct products. These shared
   limits can be exhausted by one visitor. Review host-level filtering.
   The local development API omits production quotas and expiry.
4. Verify the current branch with `git status --short`. Keep notebook
   execution outputs local. Confirm that the Actions checks pass for the
   intended commit and the remote contains Dockerfile and render.yaml.

## Artifact lifecycle

Follow the [root setup](../README.md#local-setup). Run frontend/prepare.py
on the same local snapshot as the checkpoints, then `python -m deploy.export`.
The exporter validates Phase 4 hashes before loading trusted models and
uses a deterministic ZIP member order, fixed timestamps and a versioned
manifest. Repeat exports on this machine produced identical SHA-256 values.
Each export checks exact top-ten results, individual scores, contributions and
reasons against the original engine on 112 deterministic cases. Cases include
empty histories, exclusions, popular products and random sets up to 500 seeds.
This verifies session scoring on a sample, without claiming equivalence for
historical users or every CPU and numeric library.

| Input or export | Bytes |
|---|---:|
| Popularity joblib | 37,638,650 |
| Content joblib | 67,078,212 |
| Item CF joblib | 43,341,982 |
| BPR joblib | 115,126,278 |
| Original combined files with hybrid.json | 263,185,616 |
| Compact catalogue, titles and training counts | 11,808,342 |
| Sparse TF-IDF matrix | 9,170,541 |
| Sparse item neighbourhoods | 27,939 |
| Fusion settings | 110 |
| **Compact scorer files** | **21,006,932** |
| Display shards and aggregate study before ZIP | 31,614,953 |
| Manifest | 11,764 |
| **Complete private ZIP** | **22,259,192** |

Training dependencies remain in requirements.txt. The production Python
environment uses [requirements-inference.txt](../requirements-inference.txt).
It rebuilds the sparse transpose in memory once. No training histories,
BPR embeddings, pandas, scikit-learn, PyTorch or executable pickle
deserialization are required at runtime. Docker reported 124 MB content
and 521 MB disk usage for the image. Disk size is distinct from RAM.

The container verifies a separately provided SHA-256 before unpacking,
then validates the exact member set, size, version and each checksum.
The ZIP and digest must come from trusted channels. Use read-only mounts
for local tests. For hosting, use a direct private HTTPS object URL valid
on **every restart**, with read-only scope to one archive. Rotate it before
expiry. Never expose it to Vite. Only the display directory is web mounted.
The ZIP stays outside the image, repository and CI. If startup verification
fails, restore the matching URL and digest together and redeploy.

## Runtime configuration

| Setting | Purpose |
|---|---|
| PORT | Uvicorn on 0.0.0.0, default 10000 |
| AURA_SHA256 | Required lowercase SHA-256 from private/bundle.sha256 |
| AURA_BUNDLE_URL | Secret read-only HTTPS URL for cloud startup |
| AURA_BUNDLE | Local fallback file at /run/aura/bundle.zip if no URL |
| API_DATABASE | SQLite file at /tmp/aura/sessions.sqlite3 |
| API_ORIGINS | Empty in Docker, same-origin deployment |
| VITE_API_URL | Build-time /api in Docker, no secrets |

The [Render free filesystem](https://render.com/docs/free) is ephemeral.
Treat preferences as lost after redeploy, restart or idle spin-down.
A restart of a process with the same SQLite file can preserve state, but
a replacement container has no such guarantee. The browser persists its
token and preference cache. When the server returns 401, the client clears
stale state, creates a fresh session and retries the failed operation once.
It does not replay prior likes. A local persistent volume is optional.
Do not scale replicas against independent SQLite files.

## Local verification

Tested on an Intel Core i5-12450H Windows host using Ubuntu 24.04 WSL2,
Docker Engine 29.1.3, Linux containers, UID 10001, one Uvicorn worker,
one BLAS thread and two simultaneous scoring slots. Memory and memory plus
swap were both limited to 512,000,000 bytes. Measurements use cgroup v2
memory.peak, which includes charged cache. The workload never reached the
limit or logged an OOM event.

| Checkpoint | Observed value |
|---|---:|
| Docker run to first successful /health | 2.54 s |
| Cumulative peak at readiness | 177.55 MB |
| Cumulative peak through sequential recommendation test | 177.55 MB |
| Cumulative peak after browser tests and stress observation | 209.24 MB |
| Final lifetime peak including in-container package checks | 236.54 MB |
| Remaining margin at lifetime peak | 275.46 MB |

Startup used a local mount and a built image. It excludes cloud scheduling,
image pull and remote bundle download. A mounted local bundle fits the target
with headroom under this workload. A Render cold start and sustained traffic
remain unverified.

| Operation | p50 ms | p95 ms |
|---|---:|---:|
| Direct scorer, no seeds | 0.021 | 0.023 |
| Direct scorer, one seed | 3.695 | 8.000 |
| Direct scorer, five seeds | 11.396 | 14.558 |
| Local HTTP, empty session | 2.553 | 3.254 |
| Local HTTP, one fixed seed | 5.659 | 6.416 |

Direct scoring used a separate container, ten warmups and 200 sequential
requests per case with sliding windows of popular seeds. HTTP used ten
warmups and 100 sequential requests per case, K=10, including SQLite,
serialization and loopback. The same seed was reused for HTTP, so the
latency distributions describe different workloads. A full 500-like session
handled 32 requests across eight threads in 0.98 s with consistent results
and no seen items. This is a local stress probe, not a capacity guarantee.

### Reproduce the measurements

The temporary WSL Docker installation was removed after the checks.
Use a clean Linux Docker host with cgroup v2 and access to the host PID
hierarchy. Build the image first and leave port 10000 free. The benchmark
creates a disposable container named aura-phase7. The original WSL check
used a temporary daemon with no bridge and AURA_WSL_HOST=1 on an isolated
machine. Prefer the default loopback port mapping below.

```bash
docker build -t auradiscover:local .
python3 -m deploy.benchmark
python3 -m deploy.stress
docker exec aura-phase7 cat /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.events
docker run -i --network=none --rm --memory=512000000 --memory-swap=512000000 \
  -e AURA_SHA256="$(cat private/bundle.sha256)" \
  -v "$PWD/private/bundle.zip:/run/aura/bundle.zip:ro" \
  auradiscover:local python - < deploy/inference.py
```

If Docker context scanning is slow across a Windows OneDrive mount, use
a clean Linux-native source checkout with no datasets or dependency trees,
or run `python -m deploy.build` to stage only the source files in a temporary
directory. On a bridge-free isolated WSL daemon, AURA_WSL_HOST=1 also
selects host networking for build-time package downloads.
The tested build used an isolated WSL source context. The benchmark reads
the ZIP at runtime. Run the [browser checks](../README.md#verification)
before stopping the disposable container. Stop and remove only this test
container with `docker stop aura-phase7` followed by `docker rm aura-phase7`.

Local tests passed for 43 Python cases and six production browser cases.
The HTTP probe covered health, catalogue, details, popularity, similar,
sessions, feedback, recommendations, metrics and reset. Screenshots were
reviewed at 1440×970 and 390×844. The backend test client produced a
Starlette deprecation warning for HTTPX. The image does not use that client.

## Connect GitHub to Render after clearance

1. Confirm the GitHub repository [HappySaxena/hybrid-recommender](https://github.com/HappySaxena/hybrid-recommender)
   has the reviewed master commit and green checks. Verify the object is
   privately readable and its digest matches the export.
2. In the [Render dashboard](https://dashboard.render.com/) select **New → Blueprint**.
   Connect GitHub, grant access to this repository and select **Connect**.
3. Choose a Blueprint name, branch **master** and root **render.yaml**.
   Review the [Blueprint](../render.yaml). It specifies one Docker web service,
   a free plan, /health and manual code deploys. No database or disk is declared.
4. For private GitHub Releases, use a fine-grained token scoped only to
   HappySaxena/auradiscover-models with Contents read-only. Store it as
   AURA_GITHUB_TOKEN in Render and rotate before expiry. Set AURA_BUNDLE_URL
   to the numeric asset API URL returned by GitHub for bundle.zip, and
   AURA_SHA256 to the matching local private/bundle.sha256 value. The
   current private release asset URL is
   `https://api.github.com/repos/HappySaxena/auradiscover-models/releases/assets/938836794`.
   The 22,259,192 byte upload and authenticated download both matched
   SHA-256 `93bc23c45320aa5b811fefaf17cc7af2338ff6463a2feb8f8f757ba1d359b9e1`.
   [Blueprint reference](https://render.com/docs/blueprint-spec) documents
   sync-disabled variables. Update them in the service environment for future
   releases. Check the proposed resource cost. **Stop for approval if any
   charge or plan upgrade is required.**
5. Once authorized, choose **Deploy Blueprint**. Monitor startup and health.
   Check the assigned HTTPS origin at /health, /api/products?limit=1,
   /api/popular and /insights. Refresh a product URL. In a fresh browser,
   like a product, verify a changed feed and reset. Recheck after a cold
   start. Record the tested URL and date before adding a live link.
6. For later releases, keep a previous validated archive and digest. With
   code auto-deploys off, review CI before manually deploying a matching
   commit and bundle. Changes to Blueprint infrastructure can still trigger
   updates. See [Render Blueprint setup](https://render.com/docs/infrastructure-as-code)
   and [port binding](https://render.com/docs/web-services).

## Resume bullets

- Evaluated five recommenders and four fixed ablations on 21,913 held-out
  users, identifying candidate retrieval misses for 1,042 of 1,095 known
  users in a chronological Amazon All_Beauty benchmark.
- Reduced anonymous recommendation model files from 263 MB to 21 MB,
  verified exact top-ten parity in 112 cases, and measured 6.42 ms p95
  single-seed HTTP latency in a memory-limited local Docker service.
