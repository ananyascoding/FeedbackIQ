# FeedbackIQ — Multi-Model Student Feedback Sentiment Analyzer

> AI-powered web app that analyzes student feedback using **4 NLP models** — DistilBERT, RoBERTa, SBERT, and BART — served through a clean **Flask + HTML/JS** interface with per-model tabs and a side-by-side comparison view.

---

## 📋 What the App Does

1. Pick a **Building**, **Year**, and **Categories** from the sidebar
2. Choose a model and click **Analyze Feedback** — or click **Run Comparison** to run all 4 at once
3. Each model classifies every text response as **Positive / Negative / Neutral**
4. **BART** (bart-large-cnn) generates a human-readable paragraph summary
5. Results appear in **5 tabs**: one per model + a Comparison tab that crowns the winner 👑

---

## 🧠 The 4 Models

| Model          | HuggingFace ID                                     | Approach                        | Best For                        |
| -------------- | -------------------------------------------------- | ------------------------------- | ------------------------------- |
| **DistilBERT** | `distilbert-base-uncased-finetuned-sst-2-english`  | Fine-tuned SST-2 classifier     | Fast, general-purpose sentiment |
| **RoBERTa**    | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Fine-tuned on Twitter (3-class) | Informal / short-text feedback  |
| **SBERT**      | `cross-encoder/nli-MiniLM2-L6-H768`                | Zero-shot NLI cross-encoder     | Nuanced, sentence-level context |
| **BART**       | `facebook/bart-large-mnli`                         | Zero-shot MNLI classification   | Highest capacity, most robust   |

> **Summarization** (separate from sentiment): `facebook/bart-large-cnn` — generates the AI Insight paragraph. Falls back to rule-based NLG automatically if the model is unavailable.

---

## 🚀 Quick Start (3 Steps)

### Step 1 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Do NOT install `tensorflow` or `keras`** — they conflict with the Transformers library. This app uses **PyTorch only**.

If you get errors about torch, install it explicitly first:

```bash
# CPU-only PyTorch (recommended for most laptops)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

### Step 2 — Confirm the data file is in place

Make sure `augmented_feedback.xlsx` is in the **same folder** as `app.py`:

```
feedbackiq/
├── app.py                      ← Flask backend
├── augmented_feedback.xlsx     ← Your data file (required)
├── requirements.txt
├── README.md
└── static/
    ├── index.html              ← Frontend UI
    └── chart.min.js            ← Chart.js (bundled, no CDN needed)
```

---

### Step 3 — Run the app

```bash
python app.py
```

Open your browser at → **http://localhost:5000**

The **first** run downloads model weights (~300 MB – 1.6 GB depending on which models you use). This is a one-time download; models are cached at `~/.cache/huggingface/` and load in seconds on subsequent runs.

---

## 🖥️ How to Use the App

### Sidebar (left panel)

| Control                     | What it does                                                                     |
| --------------------------- | -------------------------------------------------------------------------------- |
| **Building** dropdown       | Filter responses by hostel/building                                              |
| **Academic Year** dropdown  | Filter by FY / SY / TY                                                           |
| **Category pills**          | Toggle which feedback topics to include. Use **Select All** / **Clear** buttons. |
| **Model selector**          | Choose one of the 4 models for a single-model run                                |
| **Analyze Feedback** button | Run the selected model and show results in its tab                               |
| **Run Comparison** button   | Run all 4 models sequentially and populate the Comparison tab                    |

### Tabs (top of results area)

| Tab               | What it shows                                                                 |
| ----------------- | ----------------------------------------------------------------------------- |
| **DistilBERT**    | Full results from the DistilBERT model                                        |
| **RoBERTa**       | Full results from the RoBERTa model                                           |
| **SBERT**         | Full results from the SBERT model                                             |
| **BART**          | Full results from the BART model                                              |
| **⚡ Comparison** | Side-by-side comparison of all 4 models with winner, radar chart, and verdict |

Each model tab contains:

| Section                        | What it shows                                                  |
| ------------------------------ | -------------------------------------------------------------- |
| **Model info row**             | Model name, elapsed time, response count, confidence score     |
| **AI Insight** card            | BART-generated paragraph summary of the results                |
| **4 Metric cards**             | Total responses, positive count, negative count, neutral count |
| **Sentiment Split** chart      | Doughnut chart of overall P/N/U breakdown                      |
| **Per-Category Counts** chart  | Grouped bar chart per category                                 |
| **Sentiment Proportion** chart | Horizontal stacked bar — 100% view across all categories       |
| **Category Deep Dive**         | Click any card to expand mini bars + sample student quotes     |

### Comparison Tab

| Section                 | What it shows                                                      |
| ----------------------- | ------------------------------------------------------------------ |
| **4 Model score cards** | Confidence score, P/N/U bars, elapsed time. Winner gets 👑         |
| **Speed row**           | Side-by-side elapsed times                                         |
| **Radar chart**         | All 4 models overlaid on one chart across 4 dimensions             |
| **Grouped bar chart**   | Pos / Neg / Neutral % per model                                    |
| **Verdict**             | Written summary naming the winner, fastest model, and full ranking |

> **Confidence Score** = percentage of responses classified as Positive or Negative (not Neutral). Higher means the model was more decisive about the data.

---

## 🔁 Data Flow

```
User selects filters + model
          ↓
POST /api/analyze  (or /api/compare for all 4)
          ↓
Filter DataFrame by Building / Year / Categories
          ↓
For each row × category:
  Text present?  → Selected NLP model → Positive / Negative / Neutral
  No text?       → Rating label heuristic → Positive / Negative / Neutral
          ↓
Aggregate counts per category + overall
          ↓
BART (bart-large-cnn) generates paragraph summary
  (fallback: rule-based NLG if BART unavailable)
          ↓
JSON response → Browser renders charts, cards, and tabs
```

---

## 📡 API Reference

| Endpoint       | Method | Body                                  | Returns                      |
| -------------- | ------ | ------------------------------------- | ---------------------------- |
| `/api/meta`    | GET    | —                                     | buildings, years, categories |
| `/api/analyze` | POST   | `{building, year, categories, model}` | Single model result          |
| `/api/compare` | POST   | `{building, year, categories}`        | All 4 model results          |

**`model`** values: `"distilbert"` · `"roberta"` · `"sbert"` · `"bart"`

---

## 🔧 Troubleshooting

### ❌ "Keras 3 / TensorFlow conflict" error

```bash
pip uninstall tensorflow keras tf-keras -y
pip install -r requirements.txt
```

Verify PyTorch only:

```bash
python -c "import torch; print('PyTorch OK:', torch.__version__)"
python -c "import transformers; print('Transformers OK')"
```

---

### ❌ "No module named transformers" or "No module named torch"

```bash
pip install torch transformers --upgrade
```

---

### ❌ App starts but browser shows "Cannot reach server"

- Confirm `app.py` is running (terminal should show `FeedbackIQ is running → http://localhost:5000`)
- Confirm `augmented_feedback.xlsx` is in the same folder as `app.py`
- Check terminal for error messages

---

### ❌ Comparison is very slow

Each model is loaded and run sequentially. On first run, each model must be downloaded:

| Model                 | Download size |
| --------------------- | ------------- |
| DistilBERT            | ~260 MB       |
| RoBERTa               | ~480 MB       |
| SBERT (cross-encoder) | ~90 MB        |
| BART MNLI             | ~1.6 GB       |
| BART CNN (summarizer) | ~1.6 GB       |

After the first run, all models are cached and comparison takes seconds.

---

### ❌ Port 5000 already in use

Edit the last line of `app.py`:

```python
app.run(debug=True, port=5001, use_reloader=False)
```

Then open `http://localhost:5001`.

---

## ⚙️ System Requirements

|          | Minimum                 | Recommended               |
| -------- | ----------------------- | ------------------------- |
| Python   | 3.9+                    | 3.11+                     |
| RAM      | 4 GB                    | 16 GB (for BART)          |
| Disk     | 5 GB free               | 10 GB (all models cached) |
| OS       | Windows / macOS / Linux | —                         |
| Internet | Required on first run   | —                         |

---

## 📁 Project Structure

```
feedbackiq/
├── app.py                   — Flask backend: API routes, 4 model loaders, sentiment + NLG logic
├── augmented_feedback.xlsx  — Student feedback dataset
├── requirements.txt         — Python dependencies (PyTorch only, no TF)
├── README.md                — This file
└── static/
    ├── index.html           — Complete frontend: 5-tab UI, all charts, comparison view
    └── chart.min.js         — Chart.js (bundled locally, no CDN required)
```

## 📊 Dataset

The dataset used in this project (`augmented_feedback.xlsx`) was independently created, cleaned, categorized, and curated by me specifically for this project and its analysis pipeline.

This is an original dataset and is not sourced from any public dataset repository.

Please do not reuse, redistribute, or republish the dataset without permission.
