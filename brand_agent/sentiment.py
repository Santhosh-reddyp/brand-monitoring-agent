"""Sentiment: VADER baseline, a model trained on real labelled reviews, and optional RoBERTa.

Every scorer returns a DataFrame with label, confidence (0-1) and score (-1 to +1).
A model is never scored on reviews it was trained on.
"""
from __future__ import annotations

import emoji
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from . import sources

LABELS = ["negative", "neutral", "positive"]


def _words(text: str) -> str:
    return emoji.demojize(text, delimiters=(" ", " ")).lower()


def _from_proba(p: np.ndarray, classes) -> pd.DataFrame:
    p = pd.DataFrame(p, columns=list(classes))[LABELS]
    return pd.DataFrame({"label": p.idxmax(axis=1), "confidence": p.max(axis=1),
                         "score": p["positive"] - p["negative"]})


def vader(texts) -> pd.DataFrame:
    engine = SentimentIntensityAnalyzer()
    c = np.array([engine.polarity_scores(t)["compound"] for t in texts])
    label = np.where(c >= 0.05, "positive", np.where(c <= -0.05, "negative", "neutral"))
    return pd.DataFrame({"label": label, "confidence": np.abs(c), "score": c})


def new_model():
    features = make_union(
        TfidfVectorizer(preprocessor=_words, ngram_range=(1, 2), min_df=3, sublinear_tf=True),
        TfidfVectorizer(preprocessor=_words, analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                        sublinear_tf=True, max_features=60000),
    )
    return make_pipeline(features, LogisticRegression(C=2.0, class_weight="balanced", max_iter=2000))


def review_training_data(n: int = 40000) -> pd.DataFrame:
    """Star-rated Google Play reviews from every app EXCEPT the brands we monitor."""
    raw = sources.read_play_raw()
    raw = raw[~raw["package_name"].isin(sources.PLAY_BRANDS)].dropna(subset=["review"])
    # One Google system app is a third of the data; cap each app so none dominates.
    raw = raw.sample(frac=1, random_state=0).groupby("package_name").head(1500)
    raw = raw.assign(text=raw["review"].map(sources.scrub), truth=raw["star"].map(sources.stars_to_label))
    raw = raw[raw["text"].str.len() >= 3]
    return raw.head(n)[["text", "truth"]]


def review_model():
    ready = sources.BUNDLED / "review_model.joblib"
    if ready.exists():
        return joblib.load(ready)
    path = sources.DATA / "review_model.joblib"
    if path.exists():
        try:
            return joblib.load(path)
        except Exception:  # saved by a different library version: train again
            path.unlink()
    print("Training the review model on real star-rated reviews (first run only, about a minute)...")
    train = review_training_data()
    model = new_model().fit(train["text"], train["truth"])
    joblib.dump(model, path)
    return model


def airline_out_of_fold(df: pd.DataFrame) -> pd.DataFrame:
    """Each tweet is scored by a model that never saw it (5 folds)."""
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(new_model(), df["text"], df["truth"], cv=folds, method="predict_proba")
    return _from_proba(p, sorted(LABELS))


def roberta(texts, batch: int = 32) -> pd.DataFrame:
    """The Twitter RoBERTa model from the internship. Needs: pip install transformers torch"""
    from transformers import pipeline
    clf = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                   top_k=None, truncation=True, max_length=256)
    out = clf([t for t in texts], batch_size=batch)
    p = pd.DataFrame([{d["label"].lower(): d["score"] for d in row} for row in out])
    return _from_proba(p[LABELS].to_numpy(), LABELS)


def score(source: str, df: pd.DataFrame, engine: str = "trained") -> pd.DataFrame:
    if engine == "vader":
        s = vader(df["text"])
    elif engine == "roberta":
        s = roberta(df["text"])
    elif source == "airlines":
        s = airline_out_of_fold(df)
    else:
        m = review_model()
        s = _from_proba(m.predict_proba(df["text"]), m.classes_)
    return pd.concat([df.reset_index(drop=True), s.reset_index(drop=True)], axis=1)


def load_scored(source: str, engine: str = "trained") -> pd.DataFrame:
    """Load + score, remembering results so the dashboard and agent start fast."""
    ready = sources.BUNDLED / f"scored_{source}.csv.gz"
    if engine == "trained" and ready.exists():
        d = pd.read_csv(ready, dtype={"id": str}, keep_default_na=False, na_values={"stars": [""]})
        d["time"] = pd.to_datetime(d["time"], utc=True, format="ISO8601")
        return d
    df = sources.load(source)
    cache = sources.DATA / f"scored_{source}_{engine}.pkl"
    if cache.exists():
        try:
            old = pd.read_pickle(cache)
            if list(old["id"]) == list(df["id"]) and list(old["text"]) == list(df["text"]):
                return old
        except Exception:
            pass
    out = score(source, df, engine)
    out.to_pickle(cache)
    return out


def evaluate(source: str, engine: str) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    d = load_scored(source, engine).dropna(subset=["truth"])
    sure = d[d["confidence"] >= 0.8]
    return {
        "source": source, "engine": engine, "reviews": len(d),
        "accuracy": accuracy_score(d["truth"], d["label"]),
        "always_guess_commonest": d["truth"].value_counts(normalize=True).iloc[0],
        "macro_f1": f1_score(d["truth"], d["label"], average="macro"),
        "negatives_caught": recall_score(d["truth"], d["label"], labels=["negative"], average="macro"),
        "accuracy_when_80pct_sure": accuracy_score(sure["truth"], sure["label"]) if len(sure) else float("nan"),
        "share_80pct_sure": len(sure) / len(d),
    }
