# Project instructions

Mentor an IIT (ISM) Dhanbad CS student building a publicly deployable personalized
e-commerce recommender portfolio. Explain decisions and keep code modular,
readable, reproducible and covered by critical pytest tests. Implement only the
requested phase. Update the README checklist and report files, assumptions,
errors and review points. Phase 1A stops at setup and download tooling.

- Use Amazon Reviews 2023 All_Beauty. Check schema, download instructions and
  terms at https://amazon-reviews-2023.github.io/ before use. Keep raw data,
  secrets, generated artifacts and sensitive notebook outputs out of Git.
- Treat reviews as historical feedback. Never infer verified clicks or purchases
  from a review. Missing interactions are unknown, including when sampled for BPR.
- Split globally by time into train, validation and test. Keep timestamp ties
  together. Fit mappings, statistics and models on training history. Avoid
  future metadata and aggregate leakage. Tune hybrid weights on validation.
  Reserve test for final reporting. Never fabricate results.
- Build popularity, TF-IDF and category content filtering, item-item collaborative
  filtering and PyTorch BPR matrix factorization, then blend scores, exclude seen
  items and support cold starts. Evaluate Recall@K, NDCG@K, coverage and diversity
  with warm and cold slices.
- Use Python, NumPy, Pandas, SciPy, scikit-learn and PyTorch for ML. Target local
  RTX 2050 training within 4 GB VRAM and CPU-friendly serving. Use FastAPI,
  React, Docker, Git and pytest. Follow the phase order in README.md.
