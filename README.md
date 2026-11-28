# Detecting YouTube Comment Spam & Bilingual Sentiment Analyzer

A two-stage NLP moderation and sentiment analytics pipeline for **English and Romanized Hinglish YouTube comments**.

1. **Stage 1 — Spam Detection:** Flags promotional, scam, Telegram/WhatsApp, giveaway, and bot spam comments before sentiment scoring, using a custom **10,000-comment unbiased Indian + global dataset** across 51 videos (grouped 5-fold cross-validation by video).
2. **Stage 2 — Bilingual Sentiment Analysis:** Classifies genuine comments (or all comments when override is enabled) as **Positive** or **Negative**, trained on a balanced **6,000-comment EN + Hinglish dataset** handling Hinglish slang, short negations (e.g., *"not bad at all"*, *"accha nahi laga"*), and sarcasm.

---

## Application Preview

### 1. Single Comment Check
Runs URL/emoji cleaning, evaluates Spam probability (cutoff `0.55`), and conditionally scores Positive/Negative sentiment (cutoff `0.50`).

![Screen 1 - Single Comment Check](docs/screenshots/screen1_single_comment.png)

### 2. Batch CSV Upload & Safe Export
Supports `.csv` files up to **5 MB** and **5,000 rows** (configured in [app.py](app.py) and [.streamlit/config.toml](.streamlit/config.toml)), computing KPI metrics, distributions, filterable predictions, and formula-sanitized CSV exports. A ready-to-test sample file is included at [`data/sample_batch_test_10.csv`](data/sample_batch_test_10.csv).

![Screen 2 - Batch CSV Upload](docs/screenshots/screen2_batch_upload.png)

![Screen 2 - Batch Results Table & Export](docs/screenshots/screen2_batch_results.png)

### 3. Model Comparison & Bias Check
Displays cross-validated benchmarks, unseen-video holdout metrics, Hinglish vs. English fairness, and UCI/Lexicon bias audits.

![Screen 3 - Model Comparison & Bias Check](docs/screenshots/screen3_model_scores.png)

---

## Prerequisites

- **Python 3.10+** (developed and verified on Python **3.13.6**)
- **Git**

---

## Local Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/srn0410/Detecting_Youtube_Comment_Spam.git
cd Detecting_Youtube_Comment_Spam
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Running the Web App

Pre-trained model artifacts (`models/best_spam_model.joblib`, `models/best_sentiment_model.joblib`), thresholds, and benchmark CSVs are included in [`models/`](models/), so the application runs immediately after installing dependencies:

```bash
python -m streamlit run app.py
```

*(Using `python -m streamlit` ensures Streamlit launches reliably even if Python's `Scripts` folder is not on `PATH`.)*

Open the local URL printed in your terminal (typically `http://localhost:8501`).

### Trying Batch CSV Scoring Quickly
1. Open **Batch CSV** in the left sidebar.
2. Upload [`data/sample_batch_test_10.csv`](data/sample_batch_test_10.csv) (`10` curated English + Hinglish praise, sarcasm, and scam comments).
3. Keep `content` selected as **Text Column** and click **Run Batch Analysis**.

---

## Running Automated Tests

Verify text preprocessing, input/CSV validation, formula sanitization, prediction cutoffs, and batch scoring with:

```bash
python -m pytest -v test_app.py
```

Expected result: **10 passed** (`test_ut01` through `test_ut10`).

---

## Retraining & Notebook Experiments (Optional)

All hyperparameter sweeps (`30` Spam models + `32` Sentiment models across 5-fold `StratifiedGroupKFold` by `video_id`) are configurable in [`config.json`](config.json) and organized sequentially under [`notebooks/`](notebooks/):

- **Phase 1 — Spam Detection:** `v1_random_forest.ipynb` -> `v5_word2vec_knn.ipynb`, then `v6_model_comparison_and_selection.ipynb`
- **Phase 2 — Bilingual Sentiment:** `v7_sentiment_random_forest.ipynb` -> `v11_sentiment_word2vec_knn.ipynb`, then `v12_sentiment_comparison_and_selection.ipynb`

Execute Phase 1 notebooks `v1`–`v6` in order, followed by Phase 2 notebooks `v7`–`v12`, using Jupyter or `nbclient` to regenerate benchmarks, visual proof charts, and exported `.joblib` models.

---

## Selected Production Models & Benchmarks

| Stage | Selected Model | Cutoff | 5-Fold Unseen-Video CV | Key Fairness / Edge Check | Speed (per 1k) |
|---|---|---:|---|---|---:|
| **Stage 1: Spam** | `SVC_v4_TFIDF_8k_C1.0_balanced_sigmoid` | `0.55` | Spam F1 `0.9802` · Acc `0.9817` | Hinglish Acc `99.82%` · IN-Ham FPR `1.42%` · `12/12` custom pass | `40.05 ms` |
| **Stage 2: Sentiment** | `S_SVC_v5_TFIDF_12g_C2.0_isotonic` | `0.50` | Macro F1 `0.9875` · Acc `0.9876` | Hinglish Acc `98.91%` · Contrastive Pos `100.0%` · `18/18` custom pass | `24.85 ms` |

### Multi-Dimensional Selection Proofs

| Phase 1 — Spam Detection | Phase 2 — Bilingual Sentiment |
|---|---|
| ![Spam Proof Charts](models/model_comparison_proof.png) | ![Sentiment Proof Charts](models/sentiment_comparison_proof.png) |

---

## Project Structure

```text
Detecting_Youtube_Comment_Spam/
├── .streamlit/
│   └── config.toml                          # Server upload cap (maxUploadSize = 5 MB)
├── data/
│   ├── custom_unbiased_comments.csv         # 10,000 Spam/Ham comments (EN + Hinglish)
│   ├── custom_sentiment_comments.csv        # 6,000 Pos/Neg comments (EN + Hinglish)
│   ├── raw_uci_comments.csv                 # UCI YouTube Spam baseline (1,956 rows)
│   ├── videos_metadata.csv                  # Video IDs & categories for grouped splits
│   └── sample_batch_test_10.csv             # 10-row sample CSV for Batch CSV screen
├── docs/
│   └── screenshots/                         # Application screenshots
├── lld_diagrams/                            # PlantUML architecture & sequence diagrams
├── models/                                  # Exported .joblib models, JSON configs, benchmarks & proof PNGs
├── notebooks/                               # Sequential experiment & selection notebooks (v1–v12)
├── app.py                                   # 3-screen Streamlit web application
├── test_app.py                              # Unit & pipeline test suite (UT-01..UT-10)
├── config.json                              # Central configuration & custom test suites
├── requirements.txt                         # Python dependencies
├── Detecting_Youtube_Comment_Spam_LLD_Final.pptx
└── README.md
```
