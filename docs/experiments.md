# Experiment log and development setup

Run commands from the repository root. Phase 5 describes the full development server. The deployment image uses the compact anonymous scorer described in the [README](../README.md).

## Run from the repository root in PowerShell

Use Python 3.11. On a fresh checkout, create the isolated environment once.
The downloader uses the standard library. Preprocessing uses pandas and PyArrow.
The full experiment environment includes training and local development dependencies.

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

Open [01_exploratory_data_analysis.ipynb](../notebooks/01_exploratory_data_analysis.ipynb)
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
[verification notebook](../notebooks/02_data_preprocessing.ipynb) with the project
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

Open [the baseline notebook](../notebooks/03_popularity_content_based.ipynb)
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
[item CF notebook](../notebooks/04_item_collaborative_filtering.ipynb).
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

Open [the BPR notebook](../notebooks/05_bpr_matrix_factorization.ipynb) with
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
  A nonpositive BPR prediction can still rank highly relative to other items.
  Its explanation describes that rank. Zero-like popularity entries and
  zero-score ties are labelled explicitly when no stronger reason applies.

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
were unmeasured at the end of Phase 3. Phase 4 evaluates unseeded users.

Single-request CPU median/p95 was 7.38/15.16 ms warm and 0.022/0.026 ms cold
for the first 200 sorted users per segment, two PyTorch threads, models
in memory, including retrieval and fusion.

## Phase 4 — Frozen final evaluation

**Content led the five complete models on test NDCG@10.** The hybrid's
validation advantage did not repeat. Overall scores were 0.014579 for
content and 0.014562 for hybrid, with warm scores of 0.017403 and 0.017061.
These small differences are descriptive. No significance or business effect
is inferred.

### Reproduce from the repository root

Use the same local Phase 1C data and trusted Phase 2 and 3 artifacts.
For a fresh experiment follow the earlier phases in order before freezing.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.evaluation.freeze
.\.venv\Scripts\python.exe -m src.evaluation.final
.\.venv\Scripts\python.exe -m pytest -q
```

Freeze runs once per experiment and refuses to overwrite results/freeze.json.
Reuse the existing lock for verification. The evaluator checks SHA-256 hashes
of checkpoints, hybrid configuration, training data, catalogue, split settings
and product table before loading test rows. No refit on validation or test.
Open [07_final_evaluation](../notebooks/07_final_evaluation.ipynb) and run all
cells to inspect results and save ranking, segments, ablation, exposure and
latency PNGs. The ignored results/ directory holds metrics.csv (270 rows),
analysis.json (eligibility, anonymized examples, hardware), benchmark.csv
and the lock. Keep generated reports local.

### Protocol and exclusions

Amazon Reviews 2023 All_Beauty uses the global 80/10/10 split above,
with timestamp ties intact. Test begins 2022-01-26 13:19:56.872 UTC.
All methods rank from the same 90,369 training parent products minus everything
the user reviewed in training, even low ratings. Validation history is never
folded in. Ratings of four or five are positive historical feedback.
Unobserved preferences are unknown. Ranking measures recovery of recorded
positives, without sampled negatives, clicks or purchase assumptions.

- Of 65,673 test users, 21,998 had no positive review and 21,762 more had
  no eligible positive. All models scored the remaining 21,913.
- 46,278 positive events yielded 46,242 distinct user-product pairs after
  collapsing 36 repeats. Excluding 24,096 outside-catalogue and 13 seen
  pairs left 22,133 targets across 6,129 distinct products.
- The four retrievers use positive-user counts, TF-IDF profile cosine,
  sparse item neighbours (50, support 2, shrinkage 10) and 32-factor BPR
  (epoch 4). The hybrid uses the Phase 3 RRF weights and ten candidates per
  source for every K. Cold users without seeds get popularity. Seeding uses
  content and available CF as described above. No future review becomes a seed.
- Individual models return up to 20. The hybrid keeps at most ten per source,
  so cold lists end at ten and overall mean length at 20 is 10.395.
  The K=20 comparison measures this serving constraint as well as rank quality.
  Cold rankings are computed once per model and scored against each user's
  own targets. Native fallback and inactive embedding rules remain unchanged.

### All eligible users

At each K, precision divides hits by K, recall divides by distinct targets,
hit rate (HR) averages any-hit indicators, and MRR averages reciprocal first
hit rank (zero on misses). Binary NDCG divides the sum of 1/log2(rank + 1)
over hits by the ideal sum for min(K, target count). All are user macro
means. Empty results receive zero accuracy. Coverage divides distinct
recommendations by 90,369. Diversity is mean pairwise TF-IDF cosine distance
per list, averaged over users with at least two nonempty vectors. The CSV
includes that denominator. Empty segments have undefined metrics.

| Model | K | Precision | Recall | NDCG | HR | MRR | Coverage | Diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 5 | 0.003569 | 0.017775 | 0.009361 | 0.017843 | 0.006688 | 0.000066 | 0.993740 |
| popularity | 10 | 0.003217 | 0.032059 | 0.014123 | 0.032173 | 0.008743 | 0.000122 | 0.989031 |
| popularity | 20 | 0.002113 | 0.042121 | 0.016661 | 0.042258 | 0.009436 | 0.000232 | 0.988405 |
| content | 5 | 0.003669 | 0.018254 | 0.009840 | 0.018345 | 0.007173 | 0.042559 | 0.974064 |
| content | 10 | 0.003263 | 0.032462 | 0.014579 | 0.032629 | 0.009223 | 0.080171 | 0.971754 |
| content | 20 | 0.002131 | 0.042433 | 0.017090 | 0.042623 | 0.009907 | 0.146555 | 0.973182 |
| item_cf | 5 | 0.003587 | 0.017836 | 0.009446 | 0.017935 | 0.006785 | 0.002855 | 0.993546 |
| item_cf | 10 | 0.003231 | 0.032165 | 0.014222 | 0.032310 | 0.008846 | 0.003818 | 0.988973 |
| item_cf | 20 | 0.002117 | 0.042182 | 0.016747 | 0.042349 | 0.009535 | 0.004714 | 0.988381 |
| bpr | 5 | 0.003514 | 0.017501 | 0.009239 | 0.017569 | 0.006613 | 0.003829 | 0.993485 |
| bpr | 10 | 0.003167 | 0.031557 | 0.013926 | 0.031671 | 0.008637 | 0.006141 | 0.988953 |
| bpr | 20 | 0.002074 | 0.041345 | 0.016390 | 0.041482 | 0.009308 | 0.011021 | 0.988355 |
| hybrid | 5 | 0.003651 | 0.018132 | 0.009809 | 0.018254 | 0.007176 | 0.035477 | 0.981613 |
| hybrid | 10 | 0.003258 | 0.032386 | 0.014562 | 0.032538 | 0.009225 | 0.068641 | 0.977528 |
| hybrid | 20 | 0.001657 | 0.032933 | 0.014695 | 0.033085 | 0.009259 | 0.085505 | 0.984914 |

### Hybrid segments at 10

| Training history or target subset | Users | Targets | Recall | NDCG |
|---|---:|---:|---:|---:|
| New user | 20,818 | 21,008 | .032640 | .014431 |
| Known, zero likes | 228 | 232 | .030702 | .011960 |
| 1–4 likes | 841 | 862 | .027547 | .018971 |
| 5–19 likes | 23 | 27 | 0 | 0 |
| 20+ likes | 3 | 4 | 0 | 0 |
| All known users | 1,095 | 1,125 | .027549 | .017061 |
| Warm products | 21,913 | 22,133 | .032386 | .014562 |
| Eligible unseen-in-training products | 0 | 0 | N/A | N/A |
| Products with zero training likes | 596 | 596 | .006711 | .004676 |

User bands count distinct positive training products. Only 26 known users
had five or more, too few to draw reliable conclusions from zero hybrid hits.
Product slices restrict relevance while keeping original ranked lists.
All eligible products were reviewed in training. The zero-like slice covers
a different problem, 15,120 eligible products with no positive history.
All catalogue entries had metadata records, but 23 had empty TF-IDF vectors.
Record presence does not guarantee complete or historically accurate fields.

### Fixed ablations and errors

| RRF configuration | Overall NDCG@10 | Warm NDCG@10 |
|---|---:|---:|
| Full | .014562 | .017061 |
| Without popularity | .000750 | .015006 |
| Without content | .014100 | .007801 |
| Without item CF | .014542 | .016652 |
| Without BPR | .014584 | .017497 |

The same Phase 3 removals preserve remaining weight ratios. Removing popularity
leaves unseeded cold users with empty lists. Removing BPR slightly improved
test NDCG despite its opposite validation effect. The frozen model stays intact.

- **Retrieval.** Of 1,095 known users, 1,042 had no relevant candidate,
  22 had a relevant candidate below the top ten and 31 had a hit.
  In the first hit by sorted user ID, a content match with cosine .855 ranked
  first. In the first retrieval miss, none of 29 candidates included the
  target despite 34 training likes. In the first ranking miss, a target with
  882 likes lost a top-ten slot while a .672 cosine match ranked first.
- **Exposure.** The 904 most liked products (ties by parent ID) accounted
  for 29.82% of targets. Their mean share of hybrid top-ten lists was 96.80%
  overall and 36.02% among known users. Cold fallback explains much of this
  concentration. Head share omits empty lists. High within-list distance
  can coexist with nearly identical recommendations across users.

### CPU benchmark

Intel Core i5-12450H, 8 cores / 12 logical processors, 15.71 GiB RAM,
Windows, Python 3.11.9, CPU PyTorch 2.8.0 with two Torch threads.
Each model and segment used ten warm-up calls then the first 200 sorted
eligible users, sequential in-memory K=10 requests timed with perf_counter_ns.
No API or loading time. Process RSS immediately after loading was about
847 MiB including libraries and all checkpoints. This is a snapshot, not a peak.

| Model | Disk MB | Recorded fit s | Warm p50 / p95 ms | Cold p50 / p95 ms |
|---|---:|---:|---:|---:|
| Popularity | 37.64 | unavailable | .0059 / .0140 | .0073 / .0101 |
| Content | 67.08 | unavailable | 3.042 / 10.745 | .0042 / .0053 |
| Item CF | 43.34 | 1.89 | .0098 / .0343 | .0064 / .0080 |
| BPR | 115.13 | 87.12 | 3.733 / 4.928 | .0163 / .0181 |
| Hybrid | 263.19 | no separate fit | 8.434 / 16.863 | .0199 / .0229 |

Decimal disk MB. Hybrid size includes all four shared files and configuration.
BPR training updates and sampling took 45.90 s within the recorded fit.
Earlier runs did not log baseline fit or hybrid search durations.

### Resume bullets

- Built a four-model recommender for Amazon All_Beauty using sparse item CF,
  TF-IDF, popularity and PyTorch BPR, tuning 140 fusion configurations on
  chronological validation data.
- Evaluated five recommenders and four ablations on 21,913 held-out users,
  measuring 16.86 ms hybrid CPU p95 latency for known users and identifying
  candidate retrieval misses for 1,042 of 1,095 known users.

## Phase 5 — Local recommendation API

Run from the repository root after Phase 4. The API checks the four model
files and hybrid.json against results/freeze.json before loading them once
per process. Keep these trusted files local. No training runs on requests.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Open [interactive API docs](http://127.0.0.1:8000/docs). See the
[backend guide](../backend/README.md) for schemas, example requests and responses,
environment variables, local model verification and storage limits.
In a second terminal run `python -m backend.smoke` with the project environment.

Anonymous SQLite sessions start with popularity. Likes and high ratings
activate content and item CF. New sessions never use a historical user's BPR
embedding. All viewed or rated products and explicit likes and dislikes
are excluded before retrieval. Reset clears the session's preferences.
SQLite needs persistent local storage. Public deployment still requires
access controls and a review of product metadata rights.

## Phase 6 — AuraDiscover

Use the repository root, PowerShell, Node.js 24 and the Python environment
from Phase 5. The local catalogue, raw metadata archive and Phase 4 results
must exist before preparing the display data. In terminal one run the API.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

In terminal two prepare the assets and start Vite.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run prepare:data
npm.cmd run dev -- --host 127.0.0.1
```

Open [Discover](http://127.0.0.1:5173/) and select **Personalise my feed**.
Open the profile icon to reset preferences. The star controls record your
own rating. Hearts show products whose latest explicit feedback is a like.
A subsequent rating or dislike replaces that like. The browser keeps the
anonymous session token and local preference history in localStorage.
Quick view and full details record one view per product until reset.
Use a private browser profile on shared devices.

Optional `frontend/.env.local` setting: `VITE_API_URL=http://127.0.0.1:8000`.
Restart Vite after changes. Vite settings are public, so never put secrets
there. For another UI origin, update API_ORIGINS in the API environment
as described in [backend configuration](../backend/README.md).

- React Router, TypeScript, CSS, Lucide, Framer Motion and React Query
  power the UI. Zod validates response shapes. Search, product details,
  feedback, popular, personalized and similar rankings use FastAPI.
- The source category field was empty. Six overlapping title keyword filters
  in frontend/prepare.py provide browsing shortcuts. The filtered catalogue
  uses a local index of eligible products. Filters can misclassify items
  and never change model scores. Product photos use source metadata links
  when available. Opening the site requests images from the external image
  host. Missing images show a botanical placeholder. The generated editorial
  hero and category artwork do not represent individual catalogue listings.
- [Insights](http://127.0.0.1:5173/insights) reads aggregate Phase 4
  metrics, ablations, benchmark timings and frozen weights. The session API
  has no live per-model switch. Offline measurements do not describe current
  visitor activity.
- Re-run prepare:data after changing local inputs. The ignored public/data
  directory and dist build include catalogue metadata. Keep both local
  pending permission to redistribute. No reviewer identifiers are exported.

With both servers running, use a third terminal for checks. The Playwright
tests use installed Microsoft Edge, real local API sessions, and desktop
and mobile viewports. They check preference changes, refresh, reset, view
deduplication, search, navigation, network recovery and image failure.

```powershell
Set-Location frontend
npm.cmd run lint
npm.cmd test
npm.cmd run build
```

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
outputs. backend/ contains the API and frontend/ contains the Vite application.
