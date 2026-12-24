# Hybrid e-commerce recommender

A personalized product recommendation portfolio using Amazon Reviews 2023,
All_Beauty. Phase 3 combines four models using validation-tuned rank fusion.

## Progress

- [x] 1A. Scaffold, source checks, download script and offline tests
- [x] 1B. Download and explore reviews and metadata
- [x] 1C. Prepare data and split globally by time
- [x] 2A. Popularity, TF-IDF content recommendations and preliminary validation
- [x] 2B. Sparse item-item collaborative filtering and validation grid
- [x] 2C. BPR matrix factorization
- [x] 3. Validation-tuned hybrid, cold starts and seen-item filtering
- [ ] 4. Evaluation, warm/cold slices and experiments
- [ ] 5. FastAPI backend
- [ ] 6. React frontend
- [ ] 7. Docker, cloud deployment and documentation

## Run from the repository root in PowerShell

Use Python 3.11. On a fresh checkout, create the isolated environment once.
The downloader uses the standard library. Preprocessing uses pandas and PyArrow.
ML and serving dependencies will be added in their respective phases.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/download_all_beauty.py
```

Expect about 134 MB total in data/raw, kept compressed as All_Beauty.jsonl.gz
and meta_All_Beauty.jsonl.gz. Git exclusions do not prevent OneDrive sync.
To store outside OneDrive, choose a local directory with this command instead.

```powershell
.\.venv\Scripts\python.exe scripts/download_all_beauty.py --output-dir "$env:LOCALAPPDATA\hybrid-recommender\raw"
```

Reruns validate and reuse existing files. Append --force to refresh.
Each transfer uses a temporary file, checks required keys on the first row
and reads the gzip stream through EOF before replacement. Record the printed
SHA-256 values with your experiment notes to detect upstream changes.
These are local fingerprints. The URLs may change over time.

## Explore the data

Open [01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb)
in VS Code with the Jupyter extension. Select the project .venv kernel and run
all cells. The notebook reads data/raw directly. If you downloaded elsewhere,
edit the raw path in the first cell. No processed data is written.

The local snapshot contains 701,528 reviews. Of 631,986 users, 92.34% wrote
one review. All 112,565 reviewed parent products match metadata, but every
categories list is empty. Inspect title coverage and repeated pairs before
choosing features or history requirements.

## Phase 1C preprocessing report

After downloading both archives to data/raw, run from the repository root.

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m pytest -q
```

For custom directories call `src.preprocessing.__main__.run(raw, out)` with
two pathlib Paths. Reruns replace generated files. Run the
[verification notebook](notebooks/02_data_preprocessing.ipynb) with the project
kernel to check the saved outputs. Keep its outputs cleared before committing.

### Cleaning and coverage

The local run took 701,528 reviews (500,107 positive) to 694,253 (495,044
positive). Full JSON record comparison using sorted-key SHA-256 fingerprints
removed 7,275 exact copies. Missing required columns stop the run. After
deduplication zero rows failed the checks for nonblank trimmed string IDs,
ratings in [1, 5] and parseable integer Unix milliseconds. Invalid rows are
counted and dropped. Ratings remain numeric. At least four stars gives
is_positive=1. Other observed ratings get 0. Unobserved preferences stay unknown.

All 631,986 users and 112,565 reviewed parents remain. Of 7,599 extra
user-parent events, 324 survive, including one same-time repeat. Keep
distinct reviews as events. Count each pair once for seen-item exclusion.
No frequency filter is applied.

All reviewed parents matched the 112,590 unique metadata IDs. products.parquet
contains the full snapshot plus placeholders for unmatched reviewed parents
(empty text, has_metadata=false). Duplicate normalized metadata keys stop the run.
IDs retain case. Titles, descriptions and categories have HTML entities decoded,
lists joined and whitespace normalized. All category lists were empty.
No text or lifetime aggregates enter the splits. The Phase 2A content experiment
uses an undated snapshot separately, with the historical limitation below.

### Global split and frozen history

Choose timestamp group starts nearest cumulative 80% and 90%, preferring
earlier boundaries on equal distances and keeping three nonempty windows.
The first validation and test times are inclusive cutoffs. All times are UTC.

| Window | First event | Last event | Events | Positive |
|---|---|---|---:|---:|
| Train | 2000-11-01 04:24:18 | 2021-05-24 04:11:10.696 | 555,402 | 404,707 |
| Validation | 2021-05-24 04:11:17.011 | 2022-01-26 13:05:00.263 | 69,426 | 44,059 |
| Test | 2022-01-26 13:19:56.872 | 2023-09-09 00:39:36.666 | 69,425 | 46,278 |

Under data/processed, train.parquet, validation.parquet and test.parquet
retain source IDs. users.parquet and items.parquet assign sorted zero-based
training indices to 510,286 users and 90,369 parents. Unknown indices are -1.
Check flags before indexing arrays. catalogue.parquet separately indexes
all training parents, currently identical in membership to items. A training
review is our proxy for known availability. Metadata alone cannot establish it.
seen.parquet stores every distinct training pair regardless of rating.
split_config.json and statistics.json record the policy and counts.

Both windows simulate recommendations made at training end. Validation does
not extend test history. In training, seen_in_train marks subsequent occurrences
in stable row order for diagnostics only. In evaluation it marks membership
in the frozen seen table. Warm means both IDs occurred in training.

| Diagnostic | Validation | Test |
|---|---:|---:|
| Unique cold users / all users | 60,784 / 65,934 | 61,830 / 65,673 |
| Warm events | 3,408 | 1,617 |
| Cold user only events | 39,651 | 29,919 |
| Cold item only events | 3,503 | 2,980 |
| Both cold events | 22,864 | 34,909 |
| Distinct outside products | 12,594 | 12,705 |
| Outside events (eligible=false) | 26,367 | 37,889 |
| Seen events (all ratings) | 17 | 13 |
| Positive outside catalogue | 15,447 | 24,117 |
| Positive already seen | 16 | 13 |
| Additional eligible positive repeats | 8 | 15 |
| Unique unseen positive targets | 28,588 | 22,133 |
| Of which cold-user targets | 26,200 | 21,008 |

is_target marks the first eligible positive for each unseen pair per window.
Group by original user_id so unknown users remain distinct. Most targets require
cold-start handling. Report outside-catalogue counts alongside future ranking
metrics to make the evaluation scope clear. Reserve test for final evaluation.

## Phase 2A models and validation

After preprocessing, run from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.models
```

Open [the baseline notebook](notebooks/03_popularity_content_based.ipynb)
with the project kernel. The command writes popularity.joblib, content.joblib
and validation.csv under artifacts/. Keep these private because fitted models
contain reviewer history. Load only trusted joblib files.

Both classes in src/models accept `fit(train, catalogue, products)`,
`recommend(user_id, k=10)`, `save(path)` and class method `load(path)`.
Results contain parent_asin, score and title. Both rank the same 90,369
training parents, exclude all reviewed products regardless of rating and
break score ties by ascending parent ID.

- Popularity counts distinct reviewers with at least one rating of four or more.
- Content fits L2-normalized word TF-IDF with English stop words removed on
  eligible titles, descriptions and categories. Missing fields become empty
  strings. Category lists were empty here. Each distinct positive parent gets
  weight equal to its highest training rating minus three. A normalized weighted
  profile scores products by cosine similarity. Zero-score ties can fill short
  lists. History, product vectors and the transposed term index are sparse.
- Empty profiles and unknown users receive popularity counts as scores.
  These counts have different units from cosine scores. For onboarding,
  `recommend_from_seeds(product_ids, k=10)` equally weights distinct eligible
  seeds and excludes them. Unknown seeds are ignored. `similar_products(product_id,
  k=10)` returns only positive similarities, excludes the seed and raises
  KeyError for an unknown product.

**Metadata limitation.** Catalogue membership and reviewer histories are
training-only. The text snapshot may include edits after the cutoff. Content
results assume snapshot text was available then and cannot establish fully
historical performance. Popularity uses titles only for display. Neither
model uses lifetime ratings or counts.

### Preliminary validation at K = 10

Macro averages over users with at least one eligible unseen positive target.
Precision divides hits by 10, recall divides by target count and binary NDCG
discounts rank using log base two. Coverage is the union of displayed IDs
divided by catalogue size. Warm means present in training, even without a
positive rating. No validation seeds or test interactions were used.

| Segment | Model | Users | Precision | Recall | NDCG | Coverage |
|---|---|---:|---:|---:|---:|---:|
| Warm | Popularity | 2,112 | 0.001420 | 0.013968 | 0.007278 | 0.0122% |
| Warm | Content | 2,112 | 0.002509 | 0.023690 | 0.015974 | 13.3132% |
| Cold | Both | 25,863 | 0.002142 | 0.021298 | 0.010800 | 0.0111% |
| All | Popularity | 27,975 | 0.002088 | 0.020745 | 0.010534 | 0.0122% |
| All | Content | 27,975 | 0.002170 | 0.021479 | 0.011191 | 13.3132% |

Content reached 12,031 distinct parents versus 11 for popularity. Positive
histories allow different rankings for warm users. Cold users receive identical
lists and make up over 92% of evaluated users, limiting the overall gain.

## Phase 2B item-item collaborative filtering

After Phase 2A, run `python -m src.models.experiment_cf` in the project
environment, then `python -m pytest -q`. Open the
[item CF notebook](notebooks/04_item_collaborative_filtering.ipynb).
The experiment checks the saved baselines against training history and
re-evaluates them using the same validation targets. No test file is read.

Use `from src.models import ItemCF` and
`model = ItemCF.load("artifacts/item_cf.joblib")` for the selected model.
The Phase 2A fit, recommend, save and load interfaces apply. To reproduce
the selected configuration directly, use
`ItemCF(top_k=50, min_support=2, shrinkage=10)`. The neighbour limit is
independent of the requested recommendation count.

The binary training CSR has 510,286 users, 90,369 products and 404,522
distinct positive pairs from 404,707 positive reviews (99.999123% sparse).
Rows and columns match the Phase 1C user and item indices. Only 20,724 users
liked multiple products. Missing interactions remain unknown.

For each block of 2,048 items, sparse multiplication counts common positive
reviewers c. Drop self and low-support pairs, then score by
`c / sqrt(n_i * n_j) * c / (c + shrinkage)`, where n counts positive users.
Keep the highest scores per row, breaking ties by item ID. The pruned graph
can be asymmetric. Of 75,088 unordered co-reviewed pairs, 72,425 had one
shared reviewer. Requiring two leaves just 2,663 pairs before pruning.

Sum neighbour scores across distinct liked products and exclude every seen
item. Results with source `item_cf` come first. Fill shortages with unseen
popularity results marked `popularity`. Their scores count users and should
never be sorted together with cosine sums. `similar_products(parent_asin)`
returns only retained neighbours, an empty list for isolated items and
KeyError for unknown IDs. Titles are display-only for CF.

### Validation comparison at K = 10

The eight runs cross neighbour limits 5 and 50, minimum support 1 and 2,
and shrinkage 0 and 10. Warm NDCG selects the configuration because all cold
rankings coincide. Exact ties keep the first configuration in ascending order.

| Limit | Support | Warm NDCG, shrinkage 0 | Warm NDCG, shrinkage 10 |
|---:|---:|---:|---:|
| 5 | 1 | 0.008720 | 0.008860 |
| 5 | 2 | 0.010558 | 0.010496 |
| 50 | 1 | 0.008121 | 0.008826 |
| 50 | 2 | 0.010546 | 0.010590 |

| Segment | Model | Precision | Recall | NDCG | Coverage |
|---|---|---:|---:|---:|---:|
| Warm | Popularity | 0.001420 | 0.013968 | 0.007278 | 0.0122% |
| Warm | Content | 0.002509 | 0.023690 | 0.015974 | 13.3132% |
| Warm | Item CF | 0.001894 | 0.017645 | 0.010590 | 0.7215% |
| Cold | All three | 0.002142 | 0.021298 | 0.010800 | 0.0111% |
| All | Popularity | 0.002088 | 0.020745 | 0.010534 | 0.0122% |
| All | Content | 0.002170 | 0.021479 | 0.011191 | 13.3132% |
| All | Item CF | 0.002123 | 0.021022 | 0.010784 | 0.7215% |

| Item CF segment | Users | Full fallback | Partial fallback | Popularity slots |
|---|---:|---:|---:|---:|
| Warm | 2,112 | 79.45% | 11.93% | 88.38% |
| Cold | 25,863 | 100% | 0% | 100% |
| All | 27,975 | 98.45% | 0.90% | 99.12% |

The selected graph has 5,311 directed edges and 89,021 products without
neighbours. Warm ranking beats popularity but trails content under the
snapshot assumption. Lowering support to one at limit 50 and shrinkage 10
reduces warm fallback slots to 60.44% while lowering warm NDCG. These are
validation comparisons, with no significance claim.

### Local measurements and files

The selected fit took 1.89 s excluding file I/O and evaluation. In-memory
recommendation latency on the first 1,000 distinct target users per segment
was 0.0095/0.0624 ms warm and 0.0057/0.0063 ms cold (median/p95, one pass).
This includes fallback and excludes model load, network and API overhead.
Timing varies by machine. Under artifacts/, item_cf.joblib (43,341,982 bytes)
includes history and similarities. neighbours.npz (27,939 bytes) holds the
compressed similarity CSR in item_idx order. cf_grid.csv, cf_validation.csv
and cf_stats.json contain per-run scores, comparisons and measurements.

## Phase 2C Bayesian personalized ranking

Run with Python 3.11 from the project root after Phase 2B.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.models.experiment_bpr
```

Open [the BPR notebook](notebooks/05_bpr_matrix_factorization.ipynb) with
the project kernel. It compares the saved Phase 2B validation table against
the three BPR runs. Regenerate both if training or validation data changes.
Keep generated outputs and fitted user factors private.

- `src/models/bpr.py` reuses the sorted IDs and maximum rating per training
  pair from Popularity. Each epoch shuffles 404,522 unique positive pairs
  and draws one uniformly sampled unobserved parent per pair. The sampler
  maps random ranks to gaps in the sorted training CSR, skipping all reviews
  including low ratings. A sampled alternative has unknown preference.
  Users with no gaps are skipped. The largest observed history was 144
  distinct products out of 90,369, so none were saturated here.
- The model has two sparse-gradient embedding tables initialized from a
  zero-mean normal distribution with standard deviation 0.01. The loss is
  mean negative log-sigmoid of the positive minus sampled dot product plus
  L2 on the three participating vectors. SparseAdam updates touched rows
  without scanning the full embedding tables at every step.
- `src/models/train_bpr.py` restores the best epoch by warm validation
  NDCG@10 after four consecutive epochs without improvement. Without a
  validation frame, fit runs the configured epoch count. The CLI starts at
  64 dimensions, then compares 32 and 128. Defaults are batch size 1,024,
  learning rate 0.001, L2 0.0001, seed 42, two CPU threads and 30 epochs
  maximum. Use `--help` for overrides including `--dimensions 64` and
  `--device cpu`. Auto uses CUDA with a working GPU and CUDA-enabled PyTorch.
  Fixed seeds control initialization and sampling. Exact results may differ
  across devices and library builds.
- `BPR(BPRConfig(...)).fit(train, catalogue, products, validation)` supports
  save and load. For trusted local artifacts use
  `from src.models import BPR, BPRConfig`, then
  `model = BPR.load("artifacts/bpr.joblib")`. Call `model.recommend(user_id)`
  or `model.recommend_many(user_ids)`. The latter scores up to 128 users at
  a time. No complete user-by-item score table is materialized.
- All models use the same full target set and seen exclusions. BPR masks
  items with no positive updates, including products seen only as sampled
  alternatives. Unknown products have no candidate row. Of 2,388 warm
  validation targets, 133 lack positive training history and remain in
  the denominator. The 367 warm users without positives and all cold users
  receive popularity. Results label the score source as bpr or popularity.
  Users with factors can receive fewer than K results if candidates run out.

The experiment writes bpr_epochs.csv (warm curves), bpr_validation.csv
(all slices at each restored checkpoint), bpr_stats.json (configuration,
parameter count and timings), and bpr.joblib (best dimension, CPU weights,
mappings and training history). The checkpoint supports inference and does
not contain optimizer state for resuming training.

### BPR validation results

CPU run with PyTorch 2.8.0. The NVIDIA driver reported the GPU unavailable,
so CUDA execution remains unverified. Training seconds include sampling and
updates. Fit seconds also include initialization, validation and restoration.

| Factors | Best / run epochs | Warm NDCG@10 | Training s | Fit s |
|---:|---:|---:|---:|---:|
| 64 | 4 / 8 | 0.004801 | 65.63 | 114.30 |
| 32 | 4 / 8 | 0.005289 | 45.90 | 87.12 |
| 128 | 3 / 7 | 0.005099 | 73.34 | 115.30 |

The selected 32-dimensional model has 19,220,960 parameters and a
115,126,278-byte checkpoint. Positive updates reached 375,469 users and
75,249 items. Single-request median/p95 latency for the first 1,000 target
users per segment was 6.66/8.48 ms warm and 0.0207/0.0230 ms cold, in memory.

| Segment | Model | Precision@10 | Recall@10 | NDCG@10 | Coverage@10 |
|---|---|---:|---:|---:|---:|
| Warm | Popularity | 0.001420 | 0.013968 | 0.007278 | 0.0122% |
| Warm | Content | 0.002509 | 0.023690 | 0.015974 | 13.3132% |
| Warm | Item CF | 0.001894 | 0.017645 | 0.010590 | 0.7215% |
| Warm | BPR | 0.000947 | 0.009233 | 0.005289 | 0.7060% |
| Cold | All four | 0.002142 | 0.021298 | 0.010800 | 0.0111% |
| All | Popularity | 0.002088 | 0.020745 | 0.010534 | 0.0122% |
| All | Content | 0.002170 | 0.021479 | 0.011191 | 13.3132% |
| All | Item CF | 0.002123 | 0.021022 | 0.010784 | 0.7215% |
| All | BPR | 0.002052 | 0.020387 | 0.010384 | 0.7060% |

BPR trailed popularity on warm NDCG for every dimension. Of 2,112 warm
users, 1,269 had exactly one liked product and only 476 had multiple likes.
Limited history is a plausible contributor. In the 32-factor run, loss fell
from 0.6833 at epoch four to 0.5706 at epoch eight while warm NDCG fell from
0.005289 to 0.004742. The 25,863 cold users received identical popularity
lists. Results reflect one seed and validation selection only.

## Phase 3 — Hybrid recommendation engine

Run from the root with trusted Phase 2 checkpoints from the same training
split. Rebuild those checkpoints if preprocessing changes.

```powershell
.\.venv\Scripts\python.exe -m src.recommender.experiment
.\.venv\Scripts\python.exe -m pytest -q
```

The experiment reads validation.parquet and four local models. It writes
artifacts/hybrid.json (ranking settings, latency and failure counts),
hybrid_grid.csv (search) and hybrid_validation.csv (all metrics and slices).
These files stay local. Inspect them in notebooks/06_hybrid_recommendation.ipynb.

```python
from src.recommender import Hybrid

engine = Hybrid.load()
popular = engine.recommend(None)
seeded = engine.recommend(None, seeds=[engine.ids[0]])
# For existing users pass the training user_id to engine.recommend(user_id).
```

### Retrieval and scoring

Each model retrieves up to N unseen training-catalogue products independently.
All reviewed products and supplied seeds are excluded. Ratings of at least
four define likes. Eligible items without positive training feedback can
match through text. Products outside this catalogue remain ineligible.
Content requires a nonempty profile and positive cosine. CF uses native
neighbours only. BPR masks inactive users and items. Only popularity supplies
popularity evidence. A new user with usable seeds gets content and CF only,
possibly fewer than K results. Otherwise new users receive popularity.

Pass weights, method and pool to Hybrid.load to override the saved configuration.
Weights must be finite, nonnegative and sum to one across the four sources.
Active weights are rescaled to sum to one per request. If all available
sources have zero configured weight, the serving engine shares weight equally
across available sources. The removal experiments disable that rescue rule.

- Min-max uses (score - minimum) / (maximum - minimum) within each native
  list. A constant list, including a singleton, assigns one to every entry.
- Weighted RRF uses weight / (60 + rank), with ranks starting at one.
- Missing or nonfinite scores contribute zero. Duplicate parent IDs retain
  their first native rank per source. Sum contributions across sources and
  break ties by ascending parent ID. Results include raw scores keyed by
  source, weighted contributions, final score and evidence-based explanations.

### Validation at K = 10

Search all positive integer allocations of eight weight units across four
models. Select maximum warm NDCG, taking the first grid row on ties.
Unseeded cold rankings are fixed. The winning RRF pool of 10 assigns
12.5% popularity, 25% content, 50% item CF and 12.5% BPR.

| Method | N per model | Equal NDCG | Tuned NDCG |
|---|---:|---:|---:|
| Min-max | 10 | .015324 | .018251 |
| Min-max | 30 | .013683 | .017967 |
| RRF | 10 | .014532 | .018938 |
| RRF | 30 | .011936 | .018813 |

Coverage is the fraction of eligible IDs shown. Diversity averages within-list
pairwise TF-IDF cosine distance across users with at least two nonempty vectors.
Accuracy is macro averaged over users with eligible validation targets.

| Segment | Model | Precision | Recall | NDCG | Coverage | Diversity |
|---|---|---:|---:|---:|---:|---:|
| Warm | Popularity | .001420 | .013968 | .007278 | .000122 | .989054 |
| Warm | Content | .002509 | .023690 | .015974 | .133132 | .592521 |
| Warm | Item CF | .001894 | .017645 | .010590 | .007215 | .986235 |
| Warm | BPR | .000947 | .009233 | .005289 | .007060 | .987591 |
| Warm | Hybrid | .002983 | .027983 | .018938 | .111521 | .747243 |
| Cold | All five | .002142 | .021298 | .010800 | .000111 | .989030 |
| All | Popularity | .002088 | .020745 | .010534 | .000122 | .989032 |
| All | Content | .002170 | .021479 | .011191 | .133132 | .959095 |
| All | Item CF | .002123 | .021022 | .010784 | .007215 | .988819 |
| All | BPR | .002052 | .020387 | .010384 | .007060 | .988921 |
| All | Hybrid | .002206 | .021803 | .011414 | .111521 | .970776 |

Removing popularity, content, item CF or BPR individually while retaining
the other weight ratios gave warm NDCG of .015764, .010405, .016724 and
.018024 respectively. Removing popularity leaves cold lists empty. Content
had the largest warm impact. BPR added a small gain under this configuration.

Of 2,112 warm users, 2,027 had no target in the union, 22 lost all retrieved
targets during ranking and 63 had a top-ten hit. Retrieval limits recall.
The hybrid traded some content coverage for higher validation NDCG.
The 25,863 cold users received identical lists, diluting the overall gain.
These are selection-set results. Seeded cold accuracy and generalization
remain unmeasured. The final test split was untouched.

Single-request CPU median/p95 was 7.38/15.16 ms warm and 0.022/0.026 ms cold
for the first 200 sorted users per segment, two PyTorch threads, models
in memory, including retrieval and fusion.

## Source and review checklist

Use the [official category table and field guide](https://amazon-reviews-2023.github.io/)
and select All_Beauty review and meta links. Each gzip archive contains one
JSON object per line. The authors report about 701.5K reviews and 112.6K
reviewed items. Some items may lack metadata.

- Review fields include user_id, asin, parent_asin, timestamp, rating, text
  and verified_purchase. Review events alone do not establish clicks or purchases.
- Join on parent_asin to group variants. Check metadata key uniqueness, match
  rate and completeness of title, categories, features and description.
- Confirm timestamp units (sample suggests Unix milliseconds), UTC date range,
  duplicates, user history lengths and rating distribution before choosing
  global cutoffs. Avoid using snapshot average_rating and rating_number as
  historical features because they may include future feedback.

The [dataset card](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
and project page did not establish clear redistribution rights during review.
Keep data private and confirm applicable permissions before public use of
dataset content. Cite Hou et al. (2024),
[Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952).

## Layout

scripts/ holds the downloader and tests/ holds offline tests. Reserve
data/processed/ for derived tables, notebooks/ for exploration,
src/hybrid_recommender/ for reusable Python code and artifacts/ for generated
outputs. backend/ and frontend/ are empty placeholders.
