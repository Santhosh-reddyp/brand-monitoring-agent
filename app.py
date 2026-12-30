"""Dashboard.  streamlit run app.py"""
import json
import re
import uuid

import altair as alt
import pandas as pd
import streamlit as st

from brand_agent import agent, analysis, sentiment, sources, store

BAD, GOOD, INK, MUTED = "#B3261E", "#1B7F5C", "#1F2A37", "#9AA5B1"
SOURCES = {"Any brand, live": "live", "Past: Google Play, 2016-17": "play", "Past: airline tweets, 2015": "airlines"}

st.set_page_config(page_title="Brand monitor", layout="wide")
store.OWNER.set(st.session_state.setdefault("visitor", uuid.uuid4().hex))


RUDE = re.compile(r"\b(f+u+c+k\w*|s+h+i+t+\w*|bitch\w*|bastard\w*|asshole\w*|cunt\w*|chutiya\w*|ch[uo]+t\w*|lode|lund|lauda\w*|"
                  r"madarchod\w*|bhench\w*|behench\w*|bhosd\w*|gand|gaand\w*|bhangi\w*|randi)\b", re.I)


def quote(text: str, n: int = 400) -> str:
    """A customer's words for the screen, with abuse masked."""
    return f"\u201c{RUDE.sub(lambda m: m[0][0] + '***', text[:n])}\u201d"


@st.cache_data(show_spinner="Reading and scoring real reviews...", max_entries=6)
def scored(source: str) -> pd.DataFrame:
    return sentiment.load_scored(source)


@st.cache_data(ttl=3600, show_spinner="Collecting what people are saying...", max_entries=50)
def collect(name: str, country: str) -> tuple[pd.DataFrame, str]:
    """App reviews, Bluesky or Hacker News. At most once an hour per brand, however many people visit."""
    posts, where = sources.fetch_live(name, country)
    if posts.empty:
        return posts.assign(label=None, confidence=None, score=None), where
    return sentiment.score("live", posts), where


with st.sidebar:
    st.header("Brand monitor")
    source = SOURCES[st.radio("Reviews from", list(SOURCES))]
    if source == "live":
        with st.form("brand_form"):
            typed = st.text_input("Brand, company or product", "Swiggy", max_chars=60)
            country = st.text_input("App Store country", "in", max_chars=2).strip().lower()
            st.form_submit_button("Check this brand", type="primary")
        name = " ".join(typed.split())
        name = name.title() if name.islower() else name
        if not name or not (len(country) == 2 and country.isascii() and country.isalpha()):
            st.error("Enter a brand and a two-letter country code, such as in or us.")
            st.stop()
        brand, where = name, ""
        try:
            df, where = collect(name, country)
        except Exception as e:
            print(f"collect {name}: {type(e).__name__} {e}", flush=True)
            st.error("The review sources did not answer. Try again in a minute.")
            st.stop()
    else:
        data = scored(source)
        brands = sorted(data["brand"].unique())
        brand = st.selectbox("Brand", brands, index=brands.index("Telegram") if "Telegram" in brands else 0)
        df = data[data["brand"] == brand]
        where = "Google Play reviews" if source == "play" else "tweets to the airline"

enough = len(df) >= 30  # below this, percentages mislead
pending = store.items("pending")
st.title(brand)
if len(df):
    st.caption(f"{len(df):,} real posts from {where}, {df['time'].min():%d %b %Y} to {df['time'].max():%d %b %Y}")
if not enough:
    st.info(f"Only {len(df)} recent public posts about {brand} were found, too few for charts or percentages. "
            "Open **Run the agent**: it also looks for recent news about this brand.")

if enough:
    days = analysis.daily(df).reset_index()
    shift = analysis.shifts(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Sound negative", f"{(df['label'] == 'negative').mean():.0%}")
    c2.metric("Days that got unusually worse", int((shift["direction"] == "worse").sum()))
    c3.metric("Waiting for your approval", len(pending))
    if df["source"].iloc[0] == "discussion":
        st.caption("These are public posts, not a survey of customers, and some only mention the brand in passing. "
                   "The mood is estimated by a model trained on app reviews.")

tab_watch, tab_agent, tab_queue = st.tabs(["What changed", "Run the agent", "Approvals"])

with tab_watch:
    if not enough:
        for post in df.sort_values("time", ascending=False).head(10).itertuples() if len(df) else []:
            st.text(f"{post.time:%d %b %Y}: {quote(post.text, 300)}")
    else:
        big = analysis.biggest_complaints(df, top=3, quotes=2)
        if big:
            st.subheader("Biggest complaints")
            for col, t in zip(st.columns(len(big)), big):
                with col:
                    st.markdown(f"**{t['theme']}**")
                    st.write(f"{t['posts']} posts, {t['share_of_all_posts']:.0%} of the total")
                    for ex in t["examples"]:
                        st.text(quote(ex["text"], 220))
        st.subheader("How the mood moved")
        if days["z"].notna().sum() == 0:
            st.info("Not enough history to judge shifts yet. It needs 4 earlier days with at least 10 reviews each.")
        plot = days.dropna(subset=["index"])
        plot = plot[plot["reviews"] >= analysis.MIN_REVIEWS]
        x = alt.X("day:T", title=None)
        y = alt.Y("index:Q", title="Sentiment, -1 to +1")
        tip = [alt.Tooltip("day:T", title="Day"), alt.Tooltip("reviews:Q", title="Reviews"),
               alt.Tooltip("index:Q", title="Sentiment", format=".2f"),
               alt.Tooltip("negative_share:Q", title="Negative", format=".0%")]
        base = alt.Chart(plot)
        layers = [base.mark_circle(size=22, color=MUTED, opacity=.6).encode(x=x, y=y, tooltip=tip),
                  base.mark_line(color=INK, strokeWidth=2).encode(x=x, y="rolling_7d:Q")]
        if len(shift):
            layers.append(alt.Chart(shift).mark_point(filled=True, size=130, opacity=1).encode(
                x="day:T", y="index:Q", tooltip=tip,
                color=alt.Color("direction:N", scale=alt.Scale(domain=["worse", "better"], range=[BAD, GOOD]),
                                title="Unusual day", legend=alt.Legend(orient="top"))))
        st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")
        st.caption("Line: 7-day average. Dots: single days with 10 or more reviews.")

        if len(shift):
            options = list(shift["day"])
            day = st.selectbox("Explain a day", options, format_func=lambda d: (
                f"{d:%d %b %Y}: got {shift.set_index('day').loc[d, 'direction']}"))
            found = [t for t in analysis.explain(df, day)["themes"] if t["change_points"] > 0.5]
            if not found:
                st.write("No single complaint grew enough to explain this day.")
            for t in found[:3]:
                st.subheader(t["theme"])
                st.write(f"{t['reviews_today']} reviews. Grew from {t['share_before']:.1%} to {t['share_today']:.1%} "
                         "of everything customers wrote.")
                for ex in t["examples"]:
                    st.text(quote(ex["text"]))

with tab_agent:
    task = st.text_area("Instruction", f"Investigate {brand} and brief the brand team.", key=f"task-{brand}")
    if st.button("Run the agent", type="primary"):
        finished = False
        try:
            client, model = agent.connect()
            stop = store.claim_run()
            if stop:
                raise RuntimeError(stop)
            with st.status("Investigating...", expanded=True) as status:
                now = st.empty()
                out = agent.run(df, task[:600], client=client, model=model, brand=brand, on_note=now.caption, on_step=lambda t: st.write(
                    f"{t['step']}. {t['tool'].replace('_', ' ')}" + (" (refused)" if "error" in t["result"] else "")))
                status.update(label="Done" if out["finished"] else "Stopped without a report",
                              state="complete" if out["finished"] else "error")
            st.session_state["out"] = out
            finished = True
        except Exception as e:
            st.error(f"The agent could not run. {e}")
        if finished:
            st.rerun()  # refresh the approval count
    out = st.session_state.get("out")
    if out and out["report"] and out["report"]["brand"].lower() == brand.lower():
        r = out["report"]
        st.subheader(r["headline"])
        st.write(r["report"])
        st.markdown("**What this rests on**")
        for ev in r["evidence"]:
            if ev.get("url"):
                st.link_button(ev["text"][:90], ev["url"], type="tertiary", icon=":material/link:")
            else:
                st.text(quote(ev["text"]))
        for html in r.get("suggestions", []):
            st.html(html)  # Google asks for its related searches to be shown with grounded answers
        with st.expander("Every step the agent took"):
            st.code(json.dumps(out["trace"], indent=1, ensure_ascii=False), language="json")
        if out["queued"]:
            st.info(f"{len(out['queued'])} item(s) are waiting in Approvals.")
    elif out and not out["finished"]:
        st.warning(out["note"])

with tab_queue:
    if not pending:
        st.write("Nothing is waiting. Replies and alerts from the agent appear here.")
    for it in pending:
        with st.container(border=True):
            label = "Reply" if it["kind"] == "reply" else f"Alert, {it['severity']} severity"
            st.markdown(f"**{label}** for {it['brand']}")
            st.text(it["title"])
            body = st.text_area("Text", it["body"], key=f"b{it['n']}", label_visibility="collapsed")
            a, b, _ = st.columns([1, 1, 6])
            if a.button("Approve", key=f"a{it['n']}", type="primary"):
                store.decide(it["n"], "approved", body); st.rerun()
            if b.button("Reject", key=f"r{it['n']}"):
                store.decide(it["n"], "rejected"); st.rerun()
    done = [i for i in store.items() if i["status"] == "approved"]
    if done:
        st.subheader("Approved, ready to copy")
        for it in done[:20]:
            st.code(it["body"], language=None, wrap_lines=True)
