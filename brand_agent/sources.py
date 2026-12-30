"""Real review data only. Three sources, all returning the same columns:

id, brand, text, time (UTC), truth (negative/neutral/positive or None), stars (or None), source

  airlines  - 14,640 real tweets to US airlines, Feb 2015, labelled by people (Kaggle/Crowdflower)
  play      - real Google Play reviews, 2016-2017 (Grano et al., University of Zurich)
  live      - any brand: App Store reviews if it has a well-used app, otherwise public posts from Bluesky or Hacker News
"""
from __future__ import annotations

import hashlib
import html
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


def find_app(name: str, country: str = "in") -> tuple[str, str] | None:
    """App Store search: brand name -> (app id, app name), only if the app really carries the brand's name."""
    r = requests.get("https://itunes.apple.com/search",
                     params={"term": name, "country": country, "entity": "software", "limit": 5}, timeout=30)
    r.raise_for_status()
    for hit in r.json().get("results", []):
        if mentions(name, f"{hit.get('trackName', '')} {hit.get('sellerName', '')}"):
            return str(hit["trackId"]), hit["trackName"]
    return None


def mentions(brand: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(brand.lower())}(?!\w)", text.lower()) is not None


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


def app_reviews(brand: str, app_id: str, country: str, pages: int = 10) -> pd.DataFrame:
    """Newest App Store reviews (the feed holds at most 500)."""
    frames = []
    for page in range(1, pages + 1):
        url = f"https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            break
        got = parse_feed(r.json(), brand)
        if got.empty:
            break
        frames.append(got)
        time.sleep(0.3)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def about_brand(text: str, brand: str) -> str:
    """Keep the sentences that name the brand, plus the one after, so sentiment is about the brand."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"\S+/\S*", " ", text)  # a web address that contains the name is not talk about the brand
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
    keep = sorted({j for i, p in enumerate(parts) if mentions(brand, p) for j in (i, i + 1) if j < len(parts)})
    return " ".join(parts[j] for j in keep)[:500]


def parse_discussions(payload: dict, brand: str) -> pd.DataFrame:
    """Hacker News comments -> our columns. Author names are not kept."""
    rows = []
    for h in payload.get("hits", []):
        text = about_brand(h.get("comment_text") or "", brand)
        if text:
            rows.append({"id": "hn" + str(h["objectID"]), "brand": brand, "text": text,
                         "time": pd.to_datetime(h["created_at"], utc=True), "truth": None, "stars": float("nan"),
                         "source": "discussion"})
    return pd.DataFrame(rows, columns=COLUMNS)


def discussions(brand: str) -> pd.DataFrame:
    r = requests.get("https://hn.algolia.com/api/v1/search_by_date",
                     params={"query": f'"{brand}"', "tags": "comment", "hitsPerPage": 1000}, timeout=40)
    r.raise_for_status()
    return parse_discussions(r.json(), brand)


def bluesky_search(brand: str, sort: str = "latest", pages: int = 5) -> list[dict]:
    """Public English posts from Bluesky's open search (no account or key needed)."""
    posts, cursor = [], None
    for _ in range(pages):
        r = requests.get("https://api.bsky.app/xrpc/app.bsky.feed.searchPosts", timeout=30,
                         params={"q": f'"{brand}"', "limit": 100, "sort": sort, "lang": "en",
                                 **({"cursor": cursor} if cursor else {})})
        if r.status_code != 200:
            if not posts:
                r.raise_for_status()
            break
        page = r.json()
        posts += page.get("posts", [])
        cursor = page.get("cursor")
        if not cursor or not page.get("posts"):
            break
        time.sleep(0.3)
    return posts


def parse_bluesky(posts: list[dict], brand: str) -> pd.DataFrame:
    """Bluesky posts -> our columns. Author names are not kept."""
    rows = []
    for p in posts:
        text = about_brand(p.get("record", {}).get("text") or "", brand)
        when = pd.to_datetime(p.get("indexedAt"), utc=True, errors="coerce")
        if text and not pd.isna(when):
            rows.append({"id": "bs" + p["uri"].rsplit("/", 1)[-1], "brand": brand, "text": text, "time": when,
                         "truth": None, "stars": float("nan"), "source": "discussion"})
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_live(brand: str, country: str = "in", app_id: str | None = None) -> tuple[pd.DataFrame, str]:
    """Recent public posts about any brand, and a sentence saying where they came from.

    One kind of source at a time: app reviews and forum talk have different normal moods, so mixing them
    would create fake shifts. May return no posts at all; the agent can still search the web.
    """
    year_ago = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365)
    recent = lambda d: d[d["time"] >= year_ago] if len(d) else d  # noqa: E731
    new, where, failed = pd.DataFrame(columns=COLUMNS), "", 0
    try:
        app = (app_id, brand) if app_id else find_app(brand, country)
        if app:
            new, where = recent(app_reviews(brand, app[0], country)), f"App Store reviews of \u201c{app[1]}\u201d"
    except requests.RequestException:
        failed += 1
    if len(new) < 50:
        for place, get in (("Bluesky", lambda: parse_bluesky(bluesky_search(brand), brand)),
                           ("Hacker News", lambda: discussions(brand))):
            try:
                talk = recent(get())
                if len(talk) > len(new):
                    new, where = talk, f"public discussions on {place}"
            except requests.RequestException as e:
                print(f"{place}: {type(e).__name__} {e}", flush=True)
                failed += 1
    if failed == 3:
        raise ConnectionError("No source answered")
    path = live_path(brand, country)
    if path.exists():
        old = _read_live(path)
        if len(new) and len(old) and old["source"].iloc[0] == new["source"].iloc[0]:
            new = pd.concat([new, old], ignore_index=True)
    new = clean(new) if len(new) else new
    DATA.mkdir(exist_ok=True)
    new.to_csv(path, index=False)
    return new, where


def live_path(brand: str, country: str) -> Path:
    return DATA / f"live_{re.sub(r'[^a-z0-9]+', '_', brand.lower())}_{country}.csv"


def _read_live(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df


def load_live() -> pd.DataFrame:
    files = sorted(DATA.glob("live_*.csv"))
    if not files:
        raise FileNotFoundError("No live reviews yet. Run:  python -m brand_agent fetch Swiggy")
    return pd.concat([d for d in map(_read_live, files) if len(d)] or [pd.DataFrame(columns=COLUMNS)],
                     ignore_index=True)


def load(source: str) -> pd.DataFrame:
    return {"airlines": load_airlines, "play": load_play, "live": load_live}[source]()
