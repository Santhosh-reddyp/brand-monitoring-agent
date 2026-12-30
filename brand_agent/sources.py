"""Real review data only. Three sources, all returning the same columns:

id, brand, text, time (UTC), truth (negative/neutral/positive or None), stars (or None), source

  airlines  - 14,640 real tweets to US airlines, Feb 2015, labelled by people (Kaggle/Crowdflower)
  play      - real Google Play reviews, 2016-2017 (Grano et al., University of Zurich)
  live      - today's reviews from Apple's public App Store feed, for any app
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
BUNDLED = Path(__file__).resolve().parent.parent / "bundled"  # model and scored reviews, ready to use
COLUMNS = ["id", "brand", "text", "time", "truth", "stars", "source"]

DOWNLOADS = {
    "airlines.csv": (
        "https://raw.githubusercontent.com/satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv",
        "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e",
    ),
    "play_reviews.csv": (
        "https://raw.githubusercontent.com/sealuzh/user_quality/master/csv_files/reviews.csv",
        "6fdb54a7b17f4c886a9ef72dfa7380c7ead2cb2c0b416df9e152f9b48e53caf9",
    ),
}
PLAY_BRANDS = {
    "org.telegram.messenger": "Telegram",
    "org.wikipedia": "Wikipedia",
    "org.wordpress.android": "WordPress",
    "com.frostwire.android": "FrostWire",
}
AIRLINE_HANDLES = {"virginamerica", "united", "southwestair", "jetblue", "usairways", "americanair", "delta"}


def download(name: str) -> Path:
    """Fetch a dataset once and check it is byte-for-byte the file this project was tested on."""
    path = DATA / name
    url, sha = DOWNLOADS[name]
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != sha:
            raise RuntimeError(f"{name} has changed at its source. Not using it.")
        path.write_bytes(r.content)
    return path


def stars_to_label(stars) -> str | None:
    if pd.isna(stars):
        return None
    return "negative" if stars <= 2 else "neutral" if stars == 3 else "positive"


def scrub(text: str) -> str:
    """Remove links and personal details before anything reaches a model."""
    text = re.sub(r"https?://\S+|www\.\S+", " ", str(text))
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text)
    text = re.sub(r"(?<!\w)\+?\d[\d\s-]{8,}\d", "[number]", text)
    text = re.sub(r"@(\w+)", lambda m: m[0] if m[1].lower() in AIRLINE_HANDLES else "@user", text)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = re.sub(r'"{2,}', '"', text)
    return re.sub(r"\s+", " ", text).strip()


def mostly_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c < "\u0250" for c in letters) / len(letters) > 0.7


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].map(scrub)
    df = df[df["text"].str.len() >= 3]
    df = df[df["text"].map(mostly_latin)]
    df["id"] = df["id"].astype(str)
    df = df.drop_duplicates("id")
    # Same words, same brand, same day = a repost. Short ones ("Good") are really different people.
    repost = df.assign(d=df["time"].dt.date).duplicated(["brand", "text", "d"]) & (df["text"].str.len() > 40)
    return df[~repost].sort_values("time")[COLUMNS].reset_index(drop=True)


def load_airlines() -> pd.DataFrame:
    raw = pd.read_csv(download("airlines.csv"), dtype={"tweet_id": str})
    df = pd.DataFrame({
        "id": "tw" + raw["tweet_id"], "brand": raw["airline"], "text": raw["text"],
        "time": pd.to_datetime(raw["tweet_created"], utc=True),
        "truth": raw["airline_sentiment"], "stars": float("nan"), "source": "airlines",
    })
    return clean(df)


def read_play_raw() -> pd.DataFrame:
    raw = pd.read_csv(download("play_reviews.csv"))
    raw["time"] = pd.to_datetime(raw["date"], format="%B %d %Y", utc=True)
    return raw


def load_play() -> pd.DataFrame:
    raw = read_play_raw()
    raw = raw[raw["package_name"].isin(PLAY_BRANDS)]
    df = pd.DataFrame({
        "id": "gp" + raw["id"], "brand": raw["package_name"].map(PLAY_BRANDS), "text": raw["review"],
        "time": raw["time"], "truth": raw["star"].map(stars_to_label), "stars": raw["star"], "source": "play",
    })
    return clean(df)


def find_app(name: str, country: str = "in") -> tuple[str, str]:
    """App Store search: brand name -> (app id, app name)."""
    r = requests.get("https://itunes.apple.com/search",
                     params={"term": name, "country": country, "entity": "software", "limit": 1}, timeout=30)
    r.raise_for_status()
    hits = r.json().get("results", [])
    if not hits:
        raise ValueError(f"No app called '{name}' in the {country.upper()} App Store.")
    return str(hits[0]["trackId"]), hits[0]["trackName"]


def parse_feed(payload: dict, brand: str) -> pd.DataFrame:
    """Apple's review feed -> our columns. Reviewer names are deliberately not kept."""
    entries = payload.get("feed", {}).get("entry", [])
    if isinstance(entries, dict):  # Apple sends a bare object when there is one review
        entries = [entries]
    rows = []
    for e in entries:
        if "im:rating" not in e:
            continue
        title, body = e["title"]["label"].strip(), e["content"]["label"].strip()
        stars = int(e["im:rating"]["label"])
        rows.append({
            "id": "as" + e["id"]["label"], "brand": brand,
            "text": body if body.lower().startswith(title.lower()) else f"{title}. {body}",
            "time": pd.to_datetime(e["updated"]["label"], utc=True),
            "truth": stars_to_label(stars), "stars": stars, "source": "live",
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_live(brand: str, country: str = "in", app_id: str | None = None, pages: int = 10) -> pd.DataFrame:
    """Newest reviews for an app (the feed holds at most 500). Adds to what was collected before."""
    if app_id is None:
        app_id, found = find_app(brand, country)
        print(f"Matched '{brand}' to the app: {found}")
    frames = []
    for page in range(1, pages + 1):
        url = f"https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            if page == 1:
                r.raise_for_status()
            break
        got = parse_feed(r.json(), brand)
        if got.empty:
            break
        frames.append(got)
        time.sleep(0.5)
    if not frames:
        raise ValueError(f"Apple's feed has no reviews for {brand} ({country.upper()}).")
    new = pd.concat(frames, ignore_index=True)
    path = DATA / f"live_{re.sub(r'[^a-z0-9]+', '_', brand.lower())}_{country}.csv"
    if path.exists():
        new = pd.concat([new, _read_live(path)], ignore_index=True)
    new = clean(new)
    DATA.mkdir(exist_ok=True)
    new.to_csv(path, index=False)
    return new


def _read_live(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df


def load_live() -> pd.DataFrame:
    files = sorted(DATA.glob("live_*.csv"))
    if not files:
        raise FileNotFoundError("No live reviews yet. Run:  python -m brand_agent fetch Swiggy")
    return pd.concat([_read_live(f) for f in files], ignore_index=True)


def load(source: str) -> pd.DataFrame:
    return {"airlines": load_airlines, "play": load_play, "live": load_live}[source]()
