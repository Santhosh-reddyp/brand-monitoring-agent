"""Finding shifts and explaining them. Plain statistics, no LLM, so every number can be checked."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

WINDOW = 7          # days of history a day is compared with
MIN_HISTORY = 4     # do not judge a day with less history than this
MIN_REVIEWS = 10    # do not judge a day with fewer reviews than this
THRESHOLD = 2.0     # how many standard deviations counts as a shift

_NOISE = {"app", "just", "really", "like", "im", "ive", "dont", "cant", "didnt", "user", "amp", "http", "https",
          "united", "southwestair", "jetblue", "usairways", "americanair", "virginamerica", "delta", "telegram",
          "wordpress", "wikipedia", "frostwire", "swiggy", "zomato", "bad", "good", "worst", "best", "great", "love"}


def daily(df: pd.DataFrame) -> pd.DataFrame:
    """One row per day: sentiment index, 7-day rolling index, and z-score against the previous 7 days."""
    g = df.assign(day=df["time"].dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)).groupby("day")
    d = pd.DataFrame({"reviews": g.size(), "index": g["score"].mean(), "spread": g["score"].std(),
                      "negative_share": g["label"].apply(lambda s: (s == "negative").mean())})
    d = d.asfreq("D")
    d["reviews"] = d["reviews"].fillna(0).astype(int)
    enough = d["index"].where(d["reviews"] >= MIN_REVIEWS)
    past = enough.shift(1).rolling(WINDOW, min_periods=MIN_HISTORY)
    d["rolling_7d"] = enough.rolling(WINDOW, min_periods=1).mean()
    d["baseline"] = past.mean()
    # Two sources of noise: normal day-to-day movement, and luck of the draw on a day with few reviews.
    noise = np.sqrt(past.std() ** 2 + d["spread"] ** 2 / d["reviews"].clip(lower=1))
    d["z"] = ((enough - d["baseline"]) / noise.clip(lower=0.02)).astype(float)
    return d


def shifts(df: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    d = daily(df)
    d = d[d["z"].abs() >= threshold].copy()
    d["direction"] = np.where(d["z"] < 0, "worse", "better")
    return d.reset_index().sort_values("z")


def on_day(df: pd.DataFrame, day) -> pd.DataFrame:
    day = pd.Timestamp(day).date()
    return df[df["time"].dt.date == day]


def themes(df: pd.DataFrame, k: int = 8):
    """Topic model (NMF) over one brand's negative reviews. Returns (reviews with theme, theme names)."""
    neg = df[(df["label"] == "negative") & (df["text"].str.split().str.len() >= 4)].copy()
    if len(neg) < 40:
        return neg.assign(theme=-1, weight=0.0), {}
    own_name = set(str(df["brand"].iloc[0]).lower().split())
    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | _NOISE | own_name), min_df=3, max_df=0.4,
                          token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    x = vec.fit_transform(neg["text"].str.lower().str.replace("['\u2019]", "", regex=True))
    k = min(k, max(2, len(neg) // 25))
    nmf = NMF(k, random_state=0, init="nndsvda", max_iter=500)
    w = nmf.fit_transform(x)
    vocab = vec.get_feature_names_out()
    names = {i: ", ".join(vocab[j] for j in row.argsort()[::-1][:4]) for i, row in enumerate(nmf.components_)}
    neg["theme"], neg["weight"] = w.argmax(1), w.max(1)
    neg.loc[neg["weight"] <= 1e-9, "theme"] = -1
    return neg, names


def biggest_complaints(df: pd.DataFrame, top: int = 5, quotes: int = 3) -> list[dict]:
    """The complaint themes that matter most over the whole period."""
    neg, names = themes(df)
    out = []
    for i, name in names.items():
        hits = neg[neg["theme"] == i].sort_values(["weight", "confidence"], ascending=False)
        out.append({"theme": name, "posts": len(hits), "share_of_all_posts": round(len(hits) / len(df), 3),
                    "examples": [{"id": r.id, "text": r.text[:300]} for r in hits.head(quotes).itertuples()]})
    return sorted(out, key=lambda t: -t["posts"])[:top]


def explain(df: pd.DataFrame, day, quotes: int = 3) -> dict:
    """Which complaint themes grew on this day versus the 7 days before, with real reviews as evidence."""
    day = pd.Timestamp(day).normalize()
    neg, names = themes(df)
    when = neg["time"].dt.tz_localize(None).dt.normalize()
    today, before = neg[when == day], neg[(when < day) & (when >= day - pd.Timedelta(days=WINDOW))]
    all_when = df["time"].dt.tz_localize(None).dt.normalize()
    n_today = max(1, int((all_when == day).sum()))
    n_before = max(1, int(((all_when < day) & (all_when >= day - pd.Timedelta(days=WINDOW))).sum()))
    out = []
    for i, name in names.items():
        hits = today[today["theme"] == i]
        now, then = len(hits) / n_today, (before["theme"] == i).sum() / n_before
        best = hits.sort_values(["weight", "confidence"], ascending=False).head(quotes)
        out.append({"theme": name, "reviews_today": len(hits), "share_today": round(now, 3),
                    "share_before": round(then, 3), "change_points": round((now - then) * 100, 1),
                    "examples": [{"id": r.id, "text": r.text[:300]} for r in best.itertuples()]})
    out.sort(key=lambda t: -t["change_points"])
    return {"day": str(day.date()), "reviews_that_day": n_today, "themes": out[:5]}
