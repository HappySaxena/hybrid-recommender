# Hybrid e-commerce recommender

A personalized product recommendation portfolio using Amazon Reviews 2023,
All_Beauty. Phase 2A compares popularity and sparse content recommendations.

## Progress

- [x] 1A. Scaffold, source checks, download script and offline tests
- [x] 1B. Download and explore reviews and metadata
- [x] 1C. Prepare data and split globally by time
- [x] 2A. Popularity, TF-IDF content recommendations and preliminary validation
- [ ] 2B. Item-item collaborative filtering and BPR
- [ ] 3. Validation-tuned hybrid, cold starts and seen-item filtering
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
