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
        n = int(url.split("page=")[1].split("/")[0])
        return NS(status_code=200, json=lambda: pages.get(n, {"feed": {}}), raise_for_status=lambda: None)
    monkeypatch.setattr(sources.requests, "get", get)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    assert len(sources.fetch_live("Swiggy", app_id="989540920")) == 7
    assert len(sources.fetch_live("Swiggy", app_id="989540920")) == 7  # same reviews, no duplicates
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
    model = ScriptedModel([("list_brands", {})] * 50)
    out = agent.run(telegram, "Investigate", client=model, model="scripted", max_steps=5)
    assert not out["finished"] and len(out["trace"]) == 5


def test_busy_model_is_replaced_and_never_waits_silently(monkeypatch):
    from openai import APIStatusError, APITimeoutError
    def fail(kind, **attrs):  # the real error types, without a network
        e = kind.__new__(kind)
        e.message = "busy"
        e.__dict__.update(attrs)
        return e
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    asked, notes = [], []
    def create(model, **k):
        asked.append(model)
        if model == "a":
            raise fail(APITimeoutError)
        if model == "b":
            raise fail(APIStatusError, status_code=503)
        return "answer"
    client = NS(chat=NS(completions=NS(create=create)))
    assert agent.ask_model(client, ["a", "b", "c"], [], notes.append) == ("answer", "c")
    assert asked == ["a", "b", "b", "c"] and len(notes) >= 4
    with pytest.raises(agent.ModelUnavailable, match="overloaded"):
        agent.ask_model(client, ["b"], [], notes.append)
