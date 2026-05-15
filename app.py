"""
FeedbackIQ — Student Feedback Sentiment Analyzer
Backend: Flask  |  Models: DistilBERT, RoBERTa, SBERT, BART
"""

import os, warnings, time
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
from collections import Counter

_models = {}

app = Flask(__name__, static_folder="static")

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "augmented_feedback.xlsx")
SKIP_COLS = {"Timestamp", "Select Your Building", "Year"}

def load_df():
    df = pd.read_excel(DATA_FILE)
    df.columns = [c.strip() for c in df.columns]
    return df

def get_categories(df):
    return [c for c in df.columns if "[Text]" not in c and c not in SKIP_COLS]

SUPPORTED_MODELS = ["distilbert", "roberta", "sbert", "bart"]

def load_model(model_name):
    if model_name in _models:
        return _models[model_name]
    from transformers import pipeline
    if model_name == "distilbert":
        pipe = pipeline("sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            framework="pt", truncation=True, max_length=512)
    elif model_name == "roberta":
        pipe = pipeline("sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            framework="pt", truncation=True, max_length=512)
    elif model_name == "sbert":
        pipe = pipeline("zero-shot-classification",
            model="cross-encoder/nli-MiniLM2-L6-H768", framework="pt")
    elif model_name == "bart":
        pipe = pipeline("zero-shot-classification",
            model="facebook/bart-large-mnli", framework="pt")
    else:
        raise ValueError(f"Unknown model: {model_name}")
    _models[model_name] = pipe
    return pipe

def load_summarizer():
    if "summarizer" not in _models:
        from transformers import pipeline
        _models["summarizer"] = pipeline("summarization",
            model="facebook/bart-large-cnn", framework="pt", truncation=True)
    return _models["summarizer"]

RATING_MAP = {
    "satisfactory": "Positive", "satisfied": "Positive",
    "good": "Positive", "great": "Positive", "excellent": "Positive",
    "unsatisfactory": "Negative", "unsatisfied": "Negative",
    "bad": "Negative", "poor": "Negative",
    "neutral": "Neutral", "okay": "Neutral", "ok": "Neutral",
}

def rating_to_sentiment(r):
    return RATING_MAP.get(str(r).strip().lower(), "Neutral")

def text_to_sentiment(text, model_name, pipe):
    t = str(text).strip()
    if not t or t.lower() in {"nan", "", "none", "n/a", "-", "neutral"}:
        return "Neutral"
    try:
        if model_name == "distilbert":
            result = pipe(t[:512])[0]
            label = "Positive" if result["label"] == "POSITIVE" else "Negative"
            return label if result["score"] >= 0.65 else "Neutral"
        elif model_name == "roberta":
            result = pipe(t[:512])[0]
            lbl = result["label"].lower()
            if "positive" in lbl:
                return "Positive" if result["score"] >= 0.6 else "Neutral"
            elif "negative" in lbl:
                return "Negative" if result["score"] >= 0.6 else "Neutral"
            return "Neutral"
        elif model_name in ("sbert", "bart"):
            result = pipe(t[:512], candidate_labels=["positive", "negative", "neutral"])
            top = result["labels"][0]
            score = result["scores"][0]
            if score < 0.5:
                return "Neutral"
            return top.capitalize()
    except Exception:
        return "Neutral"
    return "Neutral"

def build_nl_summary(sentiment_counts, category_sentiments, building, year, categories, total):
    pos = sentiment_counts.get("Positive", 0)
    neg = sentiment_counts.get("Negative", 0)
    neu = sentiment_counts.get("Neutral",  0)
    cat_scores = {}
    for cat, cnts in category_sentiments.items():
        t = sum(cnts.values()) or 1
        cat_scores[cat] = (cnts.get("Positive", 0) - cnts.get("Negative", 0)) / t
    sorted_cats = sorted(cat_scores.items(), key=lambda x: x[1], reverse=True)
    best  = [c for c, s in sorted_cats if s > 0.1][:3]
    worst = [c for c, s in sorted_cats if s < -0.1][-3:]
    yr_label = {"FY": "First-Year", "SY": "Second-Year", "TY": "Third-Year"}.get(year, year)
    overall  = ("overwhelmingly positive" if pos / (total or 1) > 0.6
                else "largely negative"   if neg / (total or 1) > 0.5
                else "mixed")
    try:
        pipe = load_summarizer()
        parts = [f"Student feedback for {building}, {yr_label}.",
                 f"{total} responses: {pos} positive, {neg} negative, {neu} neutral.",
                 f"Overall: {overall}."]
        if best:  parts.append(f"Best: {', '.join(best)}.")
        if worst: parts.append(f"Needs work: {', '.join(worst)}.")
        prompt = " ".join(parts)
        if len(prompt.split()) > 40:
            return pipe(prompt, max_length=180, min_length=60, do_sample=False)[0]["summary_text"]
    except Exception:
        pass
    parts = [
        f"Based on <strong>{total} responses</strong> from <strong>{yr_label} students in {building}</strong>, "
        f"sentiment is <strong>{overall}</strong> — "
        f"<strong>{pos} positive</strong>, <strong>{neg} negative</strong>, <strong>{neu} neutral</strong>."
    ]
    if best:  parts.append(f"Top satisfaction: <strong>{', '.join(best)}</strong>.")
    if worst: parts.append(f"Areas for improvement: <strong>{', '.join(worst)}</strong>.")
    return " ".join(parts)

def run_analysis(building, year, categories, model_name):
    df       = load_df()
    all_cats = get_categories(df)
    if not categories:
        categories = all_cats
    filtered = df.copy()
    if building != "All":
        filtered = filtered[filtered["Select Your Building"] == building]
    if year != "All":
        filtered = filtered[filtered["Year"] == year]
    if filtered.empty:
        return None, "No data found for the selected filters."
    pipe = None
    model_status = "heuristic"
    t0 = time.time()
    try:
        pipe = load_model(model_name)
        model_status = model_name
    except Exception as e:
        model_status = f"heuristic ({str(e)[:60]})"
    overall_sentiments  = []
    category_sentiments = {cat: Counter() for cat in categories}
    for cat in categories:
        text_col = cat + " [Text]"
        for _, row in filtered.iterrows():
            text   = str(row.get(text_col, "")).strip()
            rating = str(row.get(cat, "")).strip()
            if pipe and text and text.lower() not in {"nan", "", "none"}:
                label = text_to_sentiment(text, model_name, pipe)
            else:
                label = rating_to_sentiment(rating)
            category_sentiments[cat][label] += 1
            overall_sentiments.append(label)
    elapsed = round(time.time() - t0, 2)
    sentiment_counts = dict(Counter(overall_sentiments))
    total            = len(overall_sentiments)
    summary_html = build_nl_summary(
        sentiment_counts, category_sentiments,
        building if building != "All" else "All Buildings",
        year     if year     != "All" else "All Years",
        categories, len(filtered)
    )
    cat_data = []
    for cat in categories:
        cnts  = dict(category_sentiments[cat])
        tot_c = sum(cnts.values()) or 1
        dom   = max(cnts, key=cnts.get) if cnts else "Neutral"
        text_col = cat + " [Text]"
        quotes = []
        if text_col in filtered.columns:
            s = (filtered[text_col].dropna().astype(str)
                 .pipe(lambda s: s[s.str.strip().str.len() > 8]))
            if len(s):
                quotes = s.sample(min(3, len(s)), random_state=42).tolist()
        cat_data.append({
            "name": cat, "counts": cnts, "dominant": dom,
            "dominant_pct": round(cnts.get(dom, 0) / tot_c * 100),
            "quotes": quotes[:3],
        })
    pos = sentiment_counts.get("Positive", 0)
    neg = sentiment_counts.get("Negative", 0)
    neu = sentiment_counts.get("Neutral",  0)
    return {
        "total_responses":   len(filtered),
        "total_data_points": total,
        "sentiment_counts":  sentiment_counts,
        "categories":        cat_data,
        "summary_html":      summary_html,
        "model_status":      model_status,
        "model_name":        model_name,
        "building":          building,
        "year":              year,
        "elapsed_sec":       elapsed,
        "confidence_score":  round((pos + neg) / (total or 1) * 100, 1),
        "pos_pct":           round(pos / (total or 1) * 100, 1),
        "neg_pct":           round(neg / (total or 1) * 100, 1),
        "neu_pct":           round(neu / (total or 1) * 100, 1),
    }, None

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)

@app.route("/api/meta")
def api_meta():
    df        = load_df()
    cats      = get_categories(df)
    buildings = sorted(df["Select Your Building"].dropna().unique().tolist())
    years     = sorted(df["Year"].dropna().unique().tolist())
    return jsonify({"buildings": buildings, "years": years, "categories": cats})

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    body       = request.json or {}
    building   = body.get("building",   "All")
    year       = body.get("year",       "All")
    categories = body.get("categories", [])
    model_name = body.get("model",      "distilbert")
    if model_name not in SUPPORTED_MODELS:
        model_name = "distilbert"
    result, err = run_analysis(building, year, categories, model_name)
    if err:
        return jsonify({"error": err}), 400
    return jsonify(result)

@app.route("/api/compare", methods=["POST"])
def api_compare():
    body       = request.json or {}
    building   = body.get("building",   "All")
    year       = body.get("year",       "All")
    categories = body.get("categories", [])
    results = {}
    for model_name in SUPPORTED_MODELS:
        result, err = run_analysis(building, year, categories, model_name)
        results[model_name] = {"error": err} if err else result
    return jsonify({"models": results, "model_list": SUPPORTED_MODELS})

if __name__ == "__main__":
    print("\n🎓 FeedbackIQ is running → http://localhost:5000\n")
    app.run(debug=True, port=5000, use_reloader=False)
