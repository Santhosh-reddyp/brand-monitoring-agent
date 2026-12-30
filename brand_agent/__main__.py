"""Command line.  python -m brand_agent --help"""
import argparse
import sys

from . import agent, analysis, sentiment, sources


def main() -> None:
    p = argparse.ArgumentParser(prog="brand_agent", description="Brand monitoring agent on real customer reviews")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="collect recent public posts about any brand")
    f.add_argument("brand"); f.add_argument("--country", default="in"); f.add_argument("--app-id")
    for name, text in (("shifts", "list unusual days and their causes (no key needed)"),
                       ("run", "let the agent investigate (needs a model key)")):
        s = sub.add_parser(name, help=text)
        s.add_argument("brand")
        s.add_argument("--source", choices=["play", "airlines", "live"], default="play")
        s.add_argument("--engine", choices=["trained", "vader", "roberta"], default="trained")
        if name == "run":
            s.add_argument("--task", help="your own instruction to the agent")
    e = sub.add_parser("evaluate", help="measure accuracy against real labels")
    e.add_argument("--roberta", action="store_true", help="also test RoBERTa (needs transformers and torch)")
    a = p.parse_args()

    if a.cmd == "fetch":
        d, where = sources.fetch_live(a.brand, a.country, a.app_id)
        print(f"{len(d)} real posts saved from {where}, {d['time'].min():%d %b %Y} to {d['time'].max():%d %b %Y}"
              if len(d) else "No collected posts. The website's agent can still search the web for this brand.")
    elif a.cmd == "evaluate":
        print("Macro-F1 is the fair score: it counts complaints, neutral and praise equally.")
        for source in ("airlines", "play"):
            for engine in ["vader", "trained"] + (["roberta"] if a.roberta else []):
                r = sentiment.evaluate(source, engine)
                print(f"{source:9} {engine:8} accuracy {r['accuracy']:.1%}  macro-F1 {r['macro_f1']:.2f}  "
                      f"(always guessing the commonest label: {r['always_guess_commonest']:.1%})  complaints caught {r['negatives_caught']:.1%}  when 80%+ sure {r['accuracy_when_80pct_sure']:.1%}")
    else:
        d = sentiment.load_scored(a.source, a.engine)
        one = d[d["brand"].str.lower() == a.brand.lower()]
        if one.empty:
            sys.exit(f"No '{a.brand}' in {a.source}. Available: {', '.join(sorted(d['brand'].unique()))}")
        if a.cmd == "shifts":
            s = analysis.shifts(one)
            print(f"{len(one)} reviews, {len(s)} unusual days")
            for r in s[s["direction"] == "worse"].head(3).itertuples():
                top = analysis.explain(one, r.day)["themes"]
                print(f"\n{r.day:%d %b %Y}: got worse, {r.reviews} reviews, {r.negative_share:.0%} negative")
                for t in [t for t in top if t["change_points"] > 1][:2]:
                    print(f"  complaint growing: {t['theme']} ({t['share_before']:.1%} -> {t['share_today']:.1%} of reviews)")
                    for x in t["examples"][:2]:
                        print(f"    \"{x['text'][:140]}\"")
        else:
            task = a.task or f"Investigate {one['brand'].iloc[0]} and brief the brand team."
            out = agent.run(one, task, on_note=lambda n: print(f"  {n}"), on_step=lambda t: print(f"  [{t['step']}] {t['tool']} {t['args']}"))
            r = out["report"]
            print(f"\n{r['headline']}\n\n{r['report']}" if r else f"\nNo report: {out['note']}")
            print(f"\n{len(out['queued'])} item(s) waiting for your approval. Open:  streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
    except Exception as e:  # a readable message instead of a page of code
        sys.exit(f"{type(e).__name__}: {e}")
