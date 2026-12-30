"""What the agent is able to do. Rules that matter are enforced here in code, not just asked for in the prompt."""
from __future__ import annotations

import re

import pandas as pd

from . import analysis, store, web

MAX_SEARCHES = 4
SURE = 0.8  # below this confidence a person handles the review
SENSITIVE = re.compile(
    r"\b(fraud|scam\w*|cheat\w*|legal|lawyer|court|police|sue|suing|injur\w*|unsafe|danger\w*|harass\w*|abus\w*|threat\w*|"
    r"racis\w*|religi\w*|god|temple|church|mosque|bud+h?[ai]\w*|disrespect\w*|dishono\w*|hindu\w*|muslim\w*|christian\w*|insult\w*|discriminat\w*|privacy|hack\w*|stolen|died|death)\b", re.I)
PROMISES = re.compile(
    r"\b(refund\w*|compensat\w*|reimburs\w*|voucher|coupon|free of charge|guarantee\w*|we promise|within \d+)\b", re.I)


def route(row) -> tuple[str, str]:
    """Who should handle a review: the agent may draft, or a person must."""
    if row.source == "discussion":
        return "human", "a forum post, not a customer asking the brand for help"
    if SENSITIVE.search(row.text):
        return "human", "sensitive subject"
    if row.confidence < SURE:
        return "human", f"model only {row.confidence:.0%} sure of the sentiment"
    return "draft", "clear and routine"


def _fn(name: str, description: str, **props) -> dict:
    optional = {k for k, v in props.items() if v.pop("optional", False)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": [k for k in props if k not in optional]}}}


_brand = lambda: {"type": "string", "description": "The brand being investigated"}  # noqa: E731
_day = lambda: {"type": "string", "description": "Day as YYYY-MM-DD"}  # noqa: E731
_ids = lambda d: {"type": "array", "items": {"type": "string"}, "description": d}  # noqa: E731

SCHEMAS = [
    _fn("overview", "Start here. How much people wrote, how negative it is, and the biggest complaints over the whole "
        "period with real examples.", brand=_brand()),
    _fn("web_search", f"Search the live web for news, reviews and forum posts about the brand. At most {MAX_SEARCHES} "
        "per run. Returns an answer and source ids such as W1 that you can cite.", question={"type": "string"}),
    _fn("find_shifts", "Days when a brand's sentiment moved unusually against its previous 7 days. Worst first.",
        brand=_brand()),
    _fn("explain_day", "Which complaint themes grew on a day versus the 7 days before, with real example reviews.",
        brand=_brand(), day=_day()),
    _fn("search_reviews", "Find real reviews containing given words. Use it to test a possible cause.",
        brand=_brand(), words={"type": "string", "description": "Words to look for; all must appear"},
        day={**_day(), "optional": True}),
    _fn("triage", "Negative reviews from a day, each marked 'draft' (you may draft a reply) or 'human' (a person must).",
        brand=_brand(), day=_day()),
    _fn("draft_reply", "Queue a public reply to ONE review for a person to approve. Never promise money or deadlines.",
        review_id={"type": "string"}, reply={"type": "string", "description": "Under 60 words"}),
    _fn("escalate", "Alert the brand team to an issue that needs a human decision.",
        brand=_brand(), title={"type": "string"}, reason={"type": "string"},
        severity={"type": "string", "enum": ["low", "medium", "high"]}, review_ids=_ids("Review or web source ids that show it")),
    _fn("finish_report", "Save the final report and stop. Call this last.",
        brand=_brand(), headline={"type": "string"},
        report={"type": "string", "description": "Plain-language: what changed, why, what to do. Under 200 words."},
        evidence_ids=_ids("2 or more review ids or web source ids you were actually shown")),
]


class Toolbox:
    """Runs tools for one agent run and remembers which reviews the agent was really shown."""

    def __init__(self, data: pd.DataFrame, brand: str | None = None):
        self.data = data
        self.name = brand or str(data["brand"].iloc[0])
        self.web: dict[str, dict] = {}
        self.searches = 0
        self.suggestions: list[str] = []
        self.by_id = data.set_index("id", drop=False)
        self.seen: set[str] = set()
        self.queued: list[int] = []
        self.report: dict | None = None

    def call(self, name: str, args: dict) -> dict:
        if name not in {s["function"]["name"] for s in SCHEMAS}:
            return {"error": f"No tool called {name}"}
        try:
            return getattr(self, name)(**args)
        except (TypeError, ValueError, KeyError) as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def _brand(self, brand: str) -> pd.DataFrame:
        d = self.data[self.data["brand"].astype(str).str.lower() == str(brand).lower()]
        if d.empty and str(brand).lower() != self.name.lower():
            raise ValueError(f"You are investigating {self.name}, not '{brand}'")
        if d.empty:
            raise ValueError(f"There are no collected posts about {self.name}. Use web_search instead")
        return d

    def _show(self, rows, n: int) -> list[dict]:
        out = []
        for r in rows.head(n).itertuples():
            self.seen.add(r.id)
            out.append({"id": r.id, "day": str(r.time.date()), "sentiment": r.label,
                        "confidence": round(float(r.confidence), 2), "customer_text": r.text[:300]})
        return out

    def overview(self, brand: str) -> dict:
        d = self._brand(brand)
        top = analysis.biggest_complaints(d)
        self.seen |= {x["id"] for t in top for x in t["examples"]}
        out = {"posts": len(d), "from": str(d["time"].min().date()), "to": str(d["time"].max().date()),
               "kind": str(d["source"].iloc[0]), "negative_share": round(float((d["label"] == "negative").mean()), 2),
               "biggest_complaints": top}
        if not top:
            out["most_negative_posts"] = self._show(d.sort_values("score"), 5)
        if len(d) < 50:
            out["warning"] = "Very few posts. Do not draw conclusions from percentages; rely on web_search."
        return out

    def web_search(self, question: str) -> dict:
        if self.searches >= MAX_SEARCHES:
            return {"error": "No searches left. Work with what you have."}
        self.searches += 1
        q = question if self.name.lower() in question.lower() else f"{self.name}: {question}"
        got = web.search(q[:400], self.name)
        if got.get("same_each_time"):
            self.searches = MAX_SEARCHES  # asking again would return the same articles
        ids = []
        for s in got["sources"]:
            i = f"W{len(self.web) + 1}"
            self.web[i] = s
            self.seen.add(i)
            ids.append({"id": i, "page": s["title"]})
        if got["suggestions"]:
            self.suggestions.append(got["suggestions"])
        return {"web_answer": got["answer"], "sources": ids, "searches_left": MAX_SEARCHES - self.searches}

    def find_shifts(self, brand: str) -> dict:
        d = self._brand(brand)
        s = analysis.shifts(d)
        days = analysis.daily(d)
        return {"brand": brand, "days_judged": int(days["z"].notna().sum()), "days_total": len(days),
                "shifts": [{"day": str(r.day.date()), "direction": r.direction, "z": round(r.z, 1),
                            "reviews": int(r.reviews), "sentiment_index": round(r.index_, 2),
                            "usual_index": round(r.baseline, 2), "negative_share": round(r.negative_share, 2)}
                           for r in s.rename(columns={"index": "index_"}).head(8).itertuples()]}

    def explain_day(self, brand: str, day: str) -> dict:
        d = self._brand(brand)
        if analysis.on_day(d, day).empty:
            return {"error": f"No {brand} reviews on {day}"}
        e = analysis.explain(d, day)
        self.seen |= {x["id"] for t in e["themes"] for x in t["examples"]}
        return e

    def search_reviews(self, brand: str, words: str, day: str | None = None) -> dict:
        d = self._brand(brand)
        if day:
            d = analysis.on_day(d, day)
        for w in words.split():
            d = d[d["text"].str.contains(re.escape(w), case=False)]
        return {"matches": len(d), "negative": int((d["label"] == "negative").sum()),
                "by_day": {str(k): int(v) for k, v in d["time"].dt.date.value_counts().head(5).items()},
                "examples": self._show(d.sort_values("score"), 6)}

    def triage(self, brand: str, day: str) -> dict:
        d = analysis.on_day(self._brand(brand), day)
        d = d[(d["label"] == "negative") & (d["text"].map(lambda t: len(set(t.lower().split()))) >= 6)].sort_values("confidence", ascending=False)
        routes = [route(r) for r in d.itertuples()]
        d = d.assign(who=[r[0] for r in routes], why=[r[1] for r in routes])
        out = {"counts": {str(k): int(v) for k, v in d["who"].value_counts().items()}}
        for who in ("draft", "human"):
            part = d[d["who"] == who]
            out[who] = [{**shown, "why": why} for shown, why in zip(self._show(part, 5), part["why"])]
        return out

    def draft_reply(self, review_id: str, reply: str) -> dict:
        if review_id not in self.seen or review_id in self.web:
            return {"error": "You have not been shown that review id. Use triage first."}
        row = self.by_id.loc[review_id]
        who, why = route(row)
        if who == "human":
            return {"error": f"Refused: a person must handle this review ({why}). Use escalate instead."}
        if PROMISES.search(reply):
            return {"error": "Refused: the reply promises money or a deadline. Rewrite it without that."}
        if len(reply.split()) > 80:
            return {"error": "Refused: too long. Keep it under 60 words."}
        n = store.add("reply", row["brand"], f"Reply to: {row['text'][:120]}", reply, [review_id])
        self.queued.append(n)
        return {"queued": n, "status": "waiting for a person to approve"}

    def escalate(self, brand: str, title: str, reason: str, severity: str, review_ids: list[str]) -> dict:
        unknown = [i for i in review_ids if i not in self.seen]
        if unknown or not review_ids:
            return {"error": f"Give review ids you were actually shown. Not recognised: {unknown}"}
        n = store.add("alert", self.name, title, reason, review_ids, severity)
        self.queued.append(n)
        return {"queued": n, "status": "brand team alerted in the queue"}

    def finish_report(self, brand: str, headline: str, report: str, evidence_ids: list[str]) -> dict:
        unknown = [i for i in evidence_ids if i not in self.seen]
        if unknown or len(set(evidence_ids)) < 2:
            return {"error": f"Needs 2+ review ids you were actually shown. Not recognised: {unknown}"}
        self.report = {"brand": self.name, "headline": headline, "report": report,
                       "suggestions": self.suggestions,
                       "evidence": [{"id": i, "text": self.web[i]["title"], "url": self.web[i]["url"]} if i in self.web
                                    else {"id": i, "text": self.by_id.loc[i, "text"]}
                                    for i in dict.fromkeys(evidence_ids)]}
        return {"saved": True}
