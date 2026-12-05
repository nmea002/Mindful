# Mindful

**A news recommender that knows when it's wrong.**

> 🚧 **Status: in progress.** See [Roadmap](#roadmap) for what's done and what's next.

Most recommender projects stop at "train a model, report accuracy." Mindful asks the questions production teams actually face:

- **Would this offline number hold up in production?**
- **When should we trust an LLM's judgment, and when should we fall back to a cheaper model?**
- **How do we know when the system has quietly started failing?**

Mindful is built on real Microsoft News click logs and is designed to measure how reliable its own decisions are, not just how accurate they look offline.

---

## How it works

```mermaid
flowchart LR
    A[User click history] --> B[User profile embedding]
    C[Article text] --> D[Article embeddings]
    B --> E[FAISS retrieval<br/>top-K candidates]
    D --> E
    E --> F[LightGBM ranker]
    F --> H[RAG LLM reranker]
    H --> J[Recommendations]
    J --> K[Prediction logs]
    K --> L[Drift monitoring]
    K --> M[Off-policy evaluation]
```

### 1. Two-stage recommender
Articles are embedded from their title and abstract. Each user is represented by the articles they've clicked. **FAISS** retrieves the top candidates by embedding similarity, and a **LightGBM** ranker reorders them using features like profile similarity, category match, popularity, and recency. Evaluated with **AUC** and **nDCG** on held-out impressions.

### 2. Retrieval-augmented LLM reranker
LightGBM scores articles from numeric features, but it never reads them. An LLM reranks LightGBM's top candidates by reading each candidate article alongside the user's history and predicting whether they'll click. Instead of stuffing a user's entire history into the prompt, Mindful **retrieves the past headlines most relevant to each candidate** via vector search. The reranker is benchmarked against the LightGBM baseline on accuracy and token cost.

### 3. Off-policy evaluation with ground truth
Before deploying a new model, teams need to estimate how it would perform using logs from the *old* system, which only recorded outcomes for what it chose to show. Mindful simulates biased logging policies on MIND's fully observed impressions, estimates the new model's click rate with **Direct Method**, **Inverse Propensity Scoring**, and **Doubly Robust** estimators, and compares each estimate to the true value.

The experiment is run twice: once with the true logging probabilities, and once with probabilities *estimated by a model*, since real logs often don't record them. This shows how much the error grows when propensities have to be guessed.

### 4. Serving and monitoring
The system is served with **FastAPI** in **Docker**, every prediction is logged, and drift is tracked with **Evidently**. Failures are deliberately injected (a broken feature, a shifted user group) to test which ones the monitoring catches.

---

## Stretch goals

**LLM deferral.** LLM calls are slow and expensive, and the LLM won't beat LightGBM everywhere. Mindful measures where it wins and whether its confidence scores are calibrated, then routes requests to the LLM only where it has proven better and falls back to the cheaper model everywhere else.

**Simulated live loop.** MIND's impressions are replayed in time order as live traffic. A contextual bandit (LinUCB or Thompson Sampling) picks articles, learns from clicks, and handles cold-start articles using their text embeddings. A retrained model is promoted only if its off-policy estimate beats the current one with confidence; otherwise it stays in shadow mode.

**Real users.** A small web app serves current headlines from public RSS feeds, logging the probability of every recommendation so the data is ready for off-policy evaluation from day one.

**Personalized RAG news digest.** Users ask questions like *"what happened with the election this week?"* Mindful retrieves relevant articles, reranks them with the recommender for that user, and has the LLM write a summary that cites its sources. Evaluated on whether every claim is supported by a cited article.

**Entity embeddings for live articles.** Live RSS articles don't come with MIND's knowledge-graph entity embeddings. If those embeddings improve the ranker, Mindful rebuilds the pipeline: entity extraction, Wikidata linking, and TransE embeddings trained with PyKEEN, validated against Microsoft's before running on live data.

---

## Dataset

[MIND (Microsoft News Dataset)](https://msnews.github.io/): about 160k English news articles and over 15 million impression logs from 1 million users. Each impression records every article a user was shown, which ones they clicked, and their click history up to that moment. 

MIND is used under the [Microsoft Research License Terms](https://msnews.github.io/) and is not redistributed in this repo. 

---

## Tech stack

| Layer | Tools |
| --- | --- |
| Data | Python, pandas / Polars, DuckDB |
| Modeling | PyTorch, LightGBM, sentence-transformers |
| Retrieval | FAISS |
| LLM | LiteLLM |
| Evaluation | Open Bandit Pipeline / custom IPS, DM, DR |
| Experiment tracking | MLflow |
| Serving | FastAPI, Docker |
| Monitoring | Evidently, Streamlit |
| CI | GitHub Actions |

---

## Roadmap

- [ ] Data loading and exploration
- [ ] Baseline recommender (FAISS retrieval + LightGBM ranker)
- [ ] Entity-embedding ablation
- [ ] Off-policy evaluation with true propensities
- [ ] Off-policy evaluation with estimated propensities
- [ ] Retrieval-augmented LLM reranker
- [ ] FastAPI serving, logging, and drift monitoring
- [ ] Stretch: LLM calibration and deferral rule
- [ ] Stretch: simulated live bandit loop
- [ ] Stretch: real-user app with RSS feeds
- [ ] Stretch: personalized RAG news digest
- [ ] Stretch: entity-embedding pipeline for live articles

---

## Results

*Coming soon.* This section will report baseline metrics, off-policy estimation error by bias level, and LLM accuracy, calibration, and cost versus the baseline.

---

## Author

**Noah Mea** · [LinkedIn](https://linkedin.com/in/noah-mea) · [Email](mailto:noahmeawork@gmail.com)