"""Dashboard.  streamlit run app.py"""
import json
import uuid

import altair as alt
import pandas as pd
import streamlit as st

from brand_agent import agent, analysis, sentiment, sources, store

BAD, GOOD, INK, MUTED = "#B3261E", "#1B7F5C", "#1F2A37", "#9AA5B1"
SOURCES = {"Live App Store": "live", "Past: Google Play, 2016-17": "play", "Past: airline tweets, 2015": "airlines"}

st.set_page_config(page_title="Brand monitor", layout="wide")
store.OWNER.set(st.session_state.setdefault("visitor", uuid.uuid4().hex))


@st.cache_data(show_spinner="Reading and scoring real reviews...", max_entries=6)
def scored(source: str, stamp: float) -> pd.DataFrame:
    return sentiment.load_scored(source)


@st.cache_data(ttl=3600, show_spinner="Collecting today's reviews from the App Store...", max_entries=50)
def collect(name: str, country: str) -> int:
    """At most once an hour per brand, however many people visit."""
    return len(sources.fetch_live(name, country))


def stamp() -> float:
    return max((f.stat().st_mtime for f in sources.DATA.glob("live_*.csv")), default=0.0)


with st.sidebar:
    st.header("Brand monitor")
    source = SOURCES[st.radio("Reviews from", list(SOURCES))]
    if source == "live":
        name = st.text_input("Brand or app name", "Swiggy", max_chars=60)
        country = st.text_input("App Store country", "in", max_chars=2).lower()
        first = "opened" not in st.session_state
        if st.button("Collect latest reviews", disabled=not name.strip()) or first:
            st.session_state["opened"] = True
            wanted = name.strip().title() if name.islower() else name.strip()
            if not (len(country) == 2 and country.isascii() and country.isalpha()):
                st.error("Use a two-letter country code, such as in or us.")
            else:
                try:
                    st.success(f"{collect(wanted, country)} reviews of {wanted}")
                    st.session_state["wanted"] = wanted
                except ValueError as e:
                    st.error(str(e))
                except Exception:
                    st.error("The App Store did not answer. Try again in a minute.")
    try:
        data = scored(source, stamp() if source == "live" else 0.0)
    except FileNotFoundError:
        st.info("Type a brand and collect its reviews to begin.")
        st.stop()
    brands = sorted(data["brand"].unique())
    start = st.session_state.get("wanted") if source == "live" else "Telegram"
    brand = st.selectbox("Brand", brands, index=brands.index(start) if start in brands else 0)

df = data[data["brand"] == brand]
days = analysis.daily(df).reset_index()
shift = analysis.shifts(df)
worse = shift[shift["direction"] == "worse"]
pending = store.items("pending")

st.title(brand)
st.caption(f"{len(df):,} real reviews, {df['time'].min():%d %b %Y} to {df['time'].max():%d %b %Y}")
c1, c2, c3 = st.columns(3)
c1.metric("Negative reviews", f"{(df['label'] == 'negative').mean():.0%}")
c2.metric("Days that got unusually worse", len(worse))
c3.metric("Waiting for your approval", len(pending))

tab_watch, tab_agent, tab_queue = st.tabs(["What changed", "Run the agent", "Approvals"])

with tab_watch:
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
                st.text(f"\u201c{ex['text']}\u201d")

with tab_agent:
    task = st.text_area("Instruction", f"Investigate {brand} and brief the brand team.")
    if st.button("Run the agent", type="primary"):
        finished = False
        try:
            client, model = agent.connect()
            stop = store.claim_run()
            if stop:
                raise RuntimeError(stop)
            with st.status("Investigating...", expanded=True) as status:
                out = agent.run(df, task[:600], client=client, model=model, on_step=lambda t: st.write(
                    f"{t['step']}. {t['tool'].replace('_', ' ')}" + (" (refused)" if "error" in t["result"] else "")))
                status.update(label="Done" if out["finished"] else "Stopped without a report",
                              state="complete" if out["finished"] else "error")
            st.session_state["out"] = out
            finished = True
        except Exception as e:
            busy = getattr(e, "status_code", None)
            st.error("The AI model is busy. Try again in a minute." if busy else f"The agent could not run. {e}")
        if finished:
            st.rerun()  # refresh the approval count
    out = st.session_state.get("out")
    if out and out["report"] and out["report"]["brand"].lower() == brand.lower():
        r = out["report"]
        st.subheader(r["headline"])
        st.write(r["report"])
        st.markdown("**Reviews this rests on**")
        for ev in r["evidence"]:
            st.text(f"\u201c{ev['text']}\u201d")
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
