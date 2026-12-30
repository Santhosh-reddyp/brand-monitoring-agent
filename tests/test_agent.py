"""Every review used here is real. The only stand-in is the language model, so tests need no key."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from brand_agent import agent, analysis, sentiment, sources, store
from brand_agent.tools import Toolbox, route

FEED = json.loads((Path(__file__).parent / "real_samples/apple_feed_swiggy.json").read_text(encoding="utf-8"))
DAY = "2016-12-08"


@pytest.fixture(scope="session")
def telegram():
    d = sentiment.load_scored("play")
    return d[d["brand"] == "Telegram"]


@pytest.fixture(autouse=True)
def private_queue(tmp_path, monkeypatch, telegram):
    monkeypatch.setattr(sources, "DATA", tmp_path)


def test_apple_feed():
    d = sources.clean(sources.parse_feed(FEED, "Swiggy"))
    assert len(d) == 7 and d["stars"].tolist()[-1] == 1
    assert d["time"].is_monotonic_increasing and str(d["time"].dt.tz) == "UTC"
    assert d["text"].str.count("The app doesn’t work on iPad").max() == 1  # title not repeated


def test_live_collection_adds_up_across_days(monkeypatch):
    pages = {1: FEED}
    def get(url, **k):
        if "algolia" in url or "bsky" in url:
            return NS(status_code=200, json=lambda: {"hits": [], "posts": []}, raise_for_status=lambda: None)
        n = int(url.split("page=")[1].split("/")[0])
        return NS(status_code=200, json=lambda: pages.get(n, {"feed": {}}), raise_for_status=lambda: None)
    monkeypatch.setattr(sources.requests, "get", get)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    assert len(sources.fetch_live("Swiggy", app_id="989540920")[0]) == 7
    assert len(sources.fetch_live("Swiggy", app_id="989540920")[0]) == 7  # same reviews, no duplicates
    assert len(sources.load_live()) == 7


def test_personal_details_removed():
    t = sources.scrub("@united call me +91 98765 43210 or a.b@mail.com @someone http://x.co/1")
    assert "@united" in t and "98765" not in t and "mail.com" not in t and "@someone" not in t and "http" not in t


def test_finds_the_real_buddha_sticker_crisis(telegram):
    assert str(analysis.shifts(telegram).iloc[0]["day"].date()) == DAY
    assert "buddha" in analysis.explain(telegram, DAY)["themes"][0]["theme"]


def test_a_day_is_never_part_of_its_own_baseline(telegram):
    full = analysis.daily(telegram).loc[DAY]
    cut = analysis.daily(telegram[telegram["time"] < "2016-12-09"]).loc[DAY]
    assert full["z"] == pytest.approx(cut["z"])


def test_guardrails(telegram):
    box = Toolbox(telegram)
    t = box.triage("Telegram", DAY)
    ok, human = t["draft"][0]["id"], t["human"][0]["id"]
    unseen = next(i for i in telegram["id"] if i not in box.seen)
    assert "error" in box.draft_reply(unseen, "Sorry about that.")
    assert "error" in box.draft_reply(human, "Sorry about that.")
    assert "error" in box.draft_reply(ok, "Sorry, we will refund you.")
    assert "error" in box.finish_report("Telegram", "h", "r", ["made-up-1", "made-up-2"])
    assert "error" in box.call("delete_everything", {})
    assert "error" in box.call("explain_day", {"brand": "Telegram", "day": "not a day"})
    assert store.items() == []
    assert box.draft_reply(ok, "Sorry about that. We are looking into it.")["queued"] == 1
    assert store.items("pending")[0]["review_ids"] == [ok]
    store.decide(1, "approved", "Edited by a person.")
    assert store.items("approved")[0]["body"] == "Edited by a person."


def test_sensitive_reviews_go_to_a_person():
    d = sources.parse_feed(FEED, "Swiggy").assign(confidence=0.99)
    assert route(next(d[d["id"] == "as14968957360"].itertuples()))[0] == "human"  # accuses the brand of fraud
    assert route(next(d[d["id"] == "as14973204824"].itertuples()))[0] == "draft"  # late order


class ScriptedModel:
    """Plays a language model that also makes mistakes, over the real OpenAI message format."""
    def __init__(self, moves):
        self.moves, self.sent = list(moves), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, model, messages, tools, **extra):
        from openai.types.chat import ChatCompletionMessage
        self.sent.append(list(messages))
        move = self.moves.pop(0)
        if callable(move):
            move = move(json.loads(messages[-1]["content"]))
        if isinstance(move, str):
            msg = ChatCompletionMessage(role="assistant", content=move)
        else:
            name, args = move
            msg = ChatCompletionMessage.model_validate({"role": "assistant", "tool_calls": [{
                "id": f"c{len(self.sent)}", "type": "function", "extra_content": {"google": {"thought_signature": "s"}},
                "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}]})
        return NS(choices=[NS(message=msg)])


def test_agent_loop_recovers_and_finishes(telegram):
    ids = []
    def after_explain(result):
        ids.extend(x["id"] for x in result["themes"][0]["examples"])
        return "I think it is the stickers."  # stops too early; should be told to file the report
    model = ScriptedModel([
        ("find_shifts", {"brand": "Telegram"}), ("explain_day", "{broken json"),
        ("explain_day", {"brand": "Telegram", "day": DAY}), after_explain,
        ("finish_report", {"brand": "Telegram", "headline": "h", "report": "r", "evidence_ids": ["fake"]}),
        lambda r: ("finish_report", {"brand": "Telegram", "headline": "h", "report": "r", "evidence_ids": ids})])
    out = agent.run(telegram, "Investigate", client=model, model="scripted")
    assert out["finished"] and len(out["report"]["evidence"]) >= 2
    assert [("error" in t["result"]) for t in out["trace"]] == [False, True, False, True, False]
    assert model.sent[1][2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "s"
    assert len(list((sources.DATA / "runs").glob("*.json"))) == 1


def test_agent_stops_at_the_step_limit(telegram):
    model = ScriptedModel([("find_shifts", {"brand": "Telegram"})] * 50)
    out = agent.run(telegram, "Investigate", client=model, model="scripted", max_steps=5)
    assert not out["finished"] and len(out["trace"]) == 5


def test_busy_model_hands_its_work_to_a_backup(telegram, monkeypatch):
    from openai import APIStatusError
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    monkeypatch.setitem(agent.BACKUPS, "a", ["b"])
    ids = [x["id"] for x in analysis.explain(telegram, DAY)["themes"][0]["examples"]]
    first = ScriptedModel([("explain_day", {"brand": "Telegram", "day": DAY})])
    second = ScriptedModel([("finish_report", {"brand": "Telegram", "headline": "h", "report": "r", "evidence_ids": ids})])
    def create(model, **k):
        if model == "a" and not first.moves:  # its free limit runs out half way
            e = APIStatusError.__new__(APIStatusError)
            e.message, e.status_code = "quota GenerateRequestsPerDay", 429
            raise e
        return (first if model == "a" else second).create(model, **k)
    notes = []
    out = agent.run(telegram, "Investigate", client=NS(chat=NS(completions=NS(create=create))), model="a", on_note=notes.append)
    assert out["finished"] and out["model"] == "b" and any("Switching" in n for n in notes)
    assert ids[0] in second.sent[0][-1]["content"]  # the backup was given the evidence already found
    assert agent._resting.pop("a") > agent.time.time() + 3600  # and the used-up model is not asked again for a while


HN = json.loads((Path(__file__).parent / "real_samples/hacker_news_nvidia.json").read_text(encoding="utf-8"))


def test_discussions_keep_only_what_is_about_the_brand():
    d = sources.clean(sources.parse_discussions(HN, "nvidia"))
    assert len(d) == 2 and d["text"].str.contains("nvidia", case=False).all()
    assert not d["text"].str.contains("<p>|&quot;|orion_").any()
    assert "powerful llm djinn" not in " ".join(d["text"])  # an earlier sentence that is not about the brand
    assert route(next(d.assign(confidence=0.99).itertuples()))[0] == "human"


def test_unrelated_app_is_not_mistaken_for_the_brand():
    assert sources.mentions("Ola", "Ola: Book Cab, Auto") and not sources.mentions("Ola", "Cola Games")


def test_brand_without_posts_can_still_be_researched(monkeypatch):
    import pandas as pd
    monkeypatch.setattr("brand_agent.web.search", lambda q, b: {
        "answer": "a", "sources": [{"title": "t1", "url": "https://x.example/1"}, {"title": "t2", "url": "https://x.example/2"}],
        "suggestions": ""})
    empty = pd.DataFrame(columns=[*sources.COLUMNS, "label", "confidence", "score"])
    model = ScriptedModel([("overview", {"brand": "Amul"}), ("web_search", {"question": "complaints"}),
                           ("finish_report", {"brand": "Amul", "headline": "h", "report": "r", "evidence_ids": ["W1", "W2"]})])
    out = agent.run(empty, "Investigate", client=model, model="scripted", brand="Amul")
    assert out["finished"] and out["report"]["evidence"][0]["url"] == "https://x.example/1"
    assert "web_search" in out["trace"][0]["result"]["error"]


def test_web_searches_are_limited(monkeypatch, telegram):
    monkeypatch.setattr("brand_agent.web.search", lambda q, b: {"answer": "a", "sources": [{"title": "t", "url": "https://x"}], "suggestions": ""})
    box = Toolbox(telegram)
    assert ["error" in box.web_search("x") for _ in range(5)] == [False] * 4 + [True]


def test_overview_leads_with_the_biggest_complaints(telegram):
    o = Toolbox(telegram).overview("Telegram")
    posts = [c["posts"] for c in o["biggest_complaints"]]
    assert posts == sorted(posts, reverse=True) and posts[0] > 100


BSKY = json.loads((Path(__file__).parent / "real_samples/bluesky_amul.json").read_text(encoding="utf-8"))["posts"]


def test_bluesky_ignores_a_web_address_that_only_contains_the_name():
    d = sources.clean(sources.parse_bluesky(BSKY, "Amul"))
    assert len(d) == 1 and "Amul Dairy staff jobs" in d["text"].iloc[0]  # not the Spanish amulet shop


def test_research_falls_back_when_google_refuses(monkeypatch):
    from brand_agent import web
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(web, "_google_refused", False)
    monkeypatch.setattr(web.requests, "post", lambda *a, **k: NS(status_code=404, text="no longer available"))
    monkeypatch.setattr(web.sources, "bluesky_search", lambda *a, **k: BSKY)
    with pytest.raises(ValueError, match="No recent articles"):  # the amulet shop is not news about Amul
        web.search("q", "Amul")
    assert web.search("q", "Joyería")["sources"][0]["url"].startswith("https://ninagatojoyeria.com")
