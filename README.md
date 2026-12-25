# AuraDiscover — Personalized Product Discovery

**[Try the live demo](https://happysaxena.github.io/hybrid-recommender/)** · Explore 36 fictional products. Like an item to see category and collection matches move up. Preferences stay in your browser.

The full local app includes an offline recommender lab. Search 90,369 products,
give feedback and see which signals contributed to each recommendation.
The Insights page compares five ranking strategies on a held-out time window.

[Experiment report](docs/experiments.md) · [API guide](backend/README.md) · [Docker and Render](docs/deployment.md) · [Evaluation notebook](notebooks/07_final_evaluation.ipynb)

![AuraDiscover landing page with the personalisation action and six category filters](docs/discover.jpg)

**Status** · Tested locally in a non-root Docker container with a 512 MB memory
limit. The measured lifetime peak was 236.54 MB, including diagnostic commands.
Public release is pending dataset and derivative redistribution clearance.
The repository contains code and editorial artwork. It excludes model bundles,
review data, private feedback and the generated product index.

## How it works

```mermaid
flowchart LR
    A[All_Beauty reviews] --> B[Clean and split by time]
    B --> C[Training catalogue and histories]
    C --> D[Popularity · TF-IDF · Item CF · BPR]
    D --> E[Validation search and freeze]
    E --> F[Held-out test report]
    E --> G[Private session model export]
    F --> G
    G --> H[Verify version and SHA-256]
    subgraph Service
      H --> I[FastAPI CPU scorer]
      J[React browser app] -->|/api| I
      I <--> K[(SQLite preferences)]
      I -->|Explanations and rankings| J
    end
```

### Offline models and online sessions

| Signal | Method | Validation-selected weight |
|---|---|---:|
| Popularity | Count distinct users who rated a product at least four stars | 12.5% |
| Content | Cosine similarity to a sparse TF-IDF profile | 25% |
| Item CF | Top 50 neighbours, minimum support 2, shrinkage 10 | 50% |
| BPR | PyTorch pairwise ranking, 32 factors, best epoch 4 | 12.5% |

The validation search compared 140 combinations of weights, fusion methods
and retrieval depths. Weighted reciprocal rank fusion keeps ten candidates
per source. Each source contributes its active weight divided by 60 plus
the one-based rank, expressed as `weight / (60 + rank)`. The engine merges
parent product IDs, removes seen products and breaks ties by ascending ID.

**Cold start.** An empty session receives popularity. Likes and ratings of
4–5 seed text and item-neighbour retrieval. Views, dislikes and ratings
exclude products from subsequent results. When neither seeded source
matches, the engine returns unseen popular items. The scorer renormalizes
weights over available sources and never counts popularity as CF evidence.
Anonymous sessions have no trained user factors, so the serving bundle omits
BPR and all reviewer mappings. BPR remains part of the offline experiment.
The anonymous service does not reproduce historical-user predictions.

## Evaluation

[Amazon Reviews 2023 All_Beauty](https://amazon-reviews-2023.github.io/)
provided 701,528 historical reviews. Removing 7,275 exact duplicates left
694,253 events. Global timestamp boundaries kept ties intact in an 80/10/10
split. Training alone determined IDs, catalogue membership, popularity,
neighbours and model parameters. Missing interactions remain unknown, including
BPR samples. A review does not establish a click or purchase.

The frozen test used 21,913 users and 22,133 distinct eligible positive
user-product pairs. Products outside training and previously reviewed products
were excluded. Validation history did not extend training. The [full report](docs/experiments.md)
covers exclusions, metrics at 5/10/20, warm and cold slices, failure examples,
training costs and reproducibility.

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage@10 | Diversity@10 |
|---|---:|---:|---:|---:|---:|
| Popularity | .003217 | .032059 | .014123 | .012% | .989031 |
| Content | .003263 | .032462 | **.014579** | **8.017%** | .971754 |
| Item CF | .003231 | .032165 | .014222 | .382% | .988973 |
| BPR | .003167 | .031557 | .013926 | .614% | .988953 |
| Hybrid | .003258 | .032386 | .014562 | 6.864% | .977528 |

Content narrowly led the five complete models on test NDCG@10. The hybrid's
warm validation advantage did not repeat. These small differences are
descriptive. Offline relevance cannot establish business impact.

| Fixed ablation | All NDCG@10 | Known users NDCG@10 |
|---|---:|---:|
| Full hybrid | .014562 | .017061 |
| Without popularity | .000750 | .015006 |
| Without content | .014100 | .007801 |
| Without item CF | .014542 | .016652 |
| Without BPR | .014584 | .017497 |

Removing popularity left unseeded cold lists empty. Removing BPR slightly
improved this test measure. We retained the original validation selection.

![Offline performance, ablations, weights and CPU latency from the production Insights page](docs/insights.jpg)

## Local setup

Use Python 3.11, Node 24, npm and Docker with Linux containers. On a fresh
checkout, review the [source and terms](docs/experiments.md#source-and-review-checklist)
before downloading. Use a private, non-synced workspace. Skip completed training
steps when working with the same trusted frozen artifacts. The freeze command
intentionally refuses to overwrite an existing experiment.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py scripts/download_all_beauty.py
& $py -m src.preprocessing
& $py -m src.models
& $py -m src.models.experiment_cf
& $py -m src.models.experiment_bpr
& $py -m src.recommender.experiment
& $py -m src.evaluation.freeze
& $py -m src.evaluation.final
& $py frontend/prepare.py
& $py -m deploy.export
```

Export verifies the frozen inputs and checks exact recommendation parity.
Only deserialize trusted joblib checkpoints. To serve the local private export:

```powershell
& $py -m deploy.build
$sha = (Get-Content private/bundle.sha256 -Raw).Trim()
$bundle = (Resolve-Path private/bundle.zip).Path
docker run --rm --name aura --memory=512000000 --memory-swap=512000000 -p 127.0.0.1:10000:10000 -e AURA_SHA256=$sha --mount "type=bind,source=$bundle,target=/run/aura/bundle.zip,readonly" auradiscover:local
```

Open [Discover](http://127.0.0.1:10000/), [Insights](http://127.0.0.1:10000/insights)
or [Swagger](http://127.0.0.1:10000/docs). For separate Vite and FastAPI
development processes, see [Phase 6](docs/experiments.md#phase-6--auradiscover).

### API

The container serves React routes and static assets alongside these JSON routes.
The separate development API omits the `/api` prefix. Detailed schemas,
examples, limits and status codes are in the [API guide](backend/README.md).

| Route | Purpose |
|---|---|
| GET /health, /api/health | Readiness after artifact verification |
| GET /api/products, /api/products/{id} | Search with q, offset, limit and retrieve details |
| GET /api/popular, /api/similar/{id} | Top 1–10 public results |
| POST /api/sessions | Issue a random bearer token |
| POST /api/feedback | Record a view, like, dislike or rating |
| POST /api/recommendations | Return up to ten ranked items with source contributions |
| POST /api/sessions/reset | Clear session preferences |
| GET /api/metrics | Rolling in-process request timings |

Use the bearer token for feedback, recommendations and reset. Local SQLite
storage is ephemeral by default. A lost session triggers one automatic retry
with a new token and clears stale browser preferences.

### Verification

With the production container running, execute the following in another terminal.
Playwright uses installed Microsoft Edge. CI checks Python tests, frontend lint
and compilation, and the data-free Docker image. Live browser tests require
the private bundle and run locally.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Set-Location frontend
npm.cmd ci
npm.cmd run lint
$env:VITE_API_URL = "/api"
npm.cmd run build
$env:PLAYWRIGHT_BASE_URL = "http://127.0.0.1:10000"
npm.cmd test
```

## Constraints and next work

- 20,818 of 21,913 test users had no training history. Only 53 of 1,095
  known users had a target in the hybrid candidate union. Investigate recall
  with a fresh validation protocol before changing fusion.
- The frozen catalogue cannot measure new-to-training products. Snapshot
  metadata has uncertain historical availability. Category fields were empty,
  so the UI uses title heuristics. Product image links can expire.
- Benchmark results describe local CPU workloads. Before wider use add
  request throttling, session retention controls, monitoring and an authorized
  persistence strategy. Review metadata and image permissions before release.

## Progress

- [x] 1A–1C · Data acquisition, cleaning and temporal splitting
- [x] 2A–2C · Popularity, content, item CF and BPR
- [x] 3 · Validation-selected hybrid
- [x] 4 · Frozen test and experiment analysis
- [x] 5 · FastAPI and SQLite
- [x] 6 · React product discovery and analytics
- [x] 7 · CPU export, Docker verification, CI workflow and [Render handoff](docs/deployment.md)
- [x] Publish and verify the fictional catalogue demo on GitHub Pages
- [x] Test the real private export through FastAPI locally and add production session limits
- [x] Support authenticated private GitHub Release downloads on Render
- [x] Upload and verify the authorized model archive in a private release
- [ ] Deploy the trained model and FastAPI on Render after data clearance and hosting setup

Dataset credit: Hou et al. (2024), [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952).
