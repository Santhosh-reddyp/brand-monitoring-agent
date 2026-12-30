# Brand monitoring agent

**Live app:** https://brand-monitoring-agent.streamlit.app

Type any brand. It reads real public posts, notices when sentiment shifts, works out why, drafts replies and alerts a person.
Rebuilt in December 2026 from the design of my AI Mini Agents internship project. All results below come from this version.

## Start (Mac)

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

The trained model and scored reviews are in `bundled/`, so it opens quickly. Delete that folder to download the raw
data and train from scratch. The airline file in it is adapted from Crowdflower's dataset and stays under CC BY-NC-SA 4.0.
"What changed" works straight away. To switch on the agent:

1. Get a free Gemini key at https://aistudio.google.com/apikey
2. Copy `.env.example` to `.env`, paste the key after `GEMINI_API_KEY=`, save, and restart.

OpenAI and Grok keys also work. So does any OpenAI-compatible server (set `LLM_BASE_URL` and `AGENT_MODEL`).

## Commands

```
source .venv/bin/activate
python -m brand_agent shifts Telegram          # unusual days and causes, no key needed
python -m brand_agent run Telegram             # the agent investigates
python -m brand_agent fetch Swiggy             # collect today's App Store reviews (India)
python -m brand_agent run Swiggy --source live
python -m brand_agent evaluate                 # accuracy against real labels
python -m pytest -q                            # tests
```

## Data: all real

| Source | What | Truth label |
|---|---|---|
| Airline tweets | 14,640 tweets, Feb 2015 (Kaggle "Twitter US Airline Sentiment", Crowdflower, CC BY-NC-SA 4.0) | Judged by people |
| Google Play | 288,065 reviews of 395 apps (Grano et al., University of Zurich) | Star rating |
| Any brand, live | App Store reviews if the brand has a well-used app, otherwise public Bluesky posts (up to 500) or Hacker News comments (up to 1,000), whichever has more, last 12 months | Star rating, or none |
| Live web | Google Search through Gemini if the key's plan allows it, otherwise articles people shared on Bluesky; always with links | None |

Files are downloaded from the source and checked against a fingerprint. Reviewer names, emails, phone numbers and links
are removed. The airline licence is non-commercial, so do not sell a product built on it.

## How it works

1. **Clean**: remove personal details, reposts and reviews not in Latin script.
2. **Score sentiment**: VADER is the baseline. The main model is TF-IDF + logistic regression trained on real labels.
   It is never tested on reviews it learned from. RoBERTa is optional: `pip install transformers torch`, then `--engine roberta`.
3. **Detect shifts**: each day is compared with its previous 7 days. 2 standard deviations or more is flagged, allowing for days with few reviews.
4. **Explain**: a topic model finds which complaints grew that day, with the reviews that show it.
5. **Agent**: the language model picks its own next tool from 9, checks its explanation, drafts, escalates and reports.

Rules enforced in code, not just requested in the prompt:

- It cannot cite a review it was not shown.
- It cannot reply where the model is under 80% sure, or on sensitive subjects such as fraud, religion or safety. Those go to a person.
- It cannot promise refunds or deadlines.
- It cannot send anything. A person approves every item, then copies it.

## Measured results

| Test | Model | Macro-F1 | Complaints caught | Accuracy | Always guessing the commonest label |
|---|---|---|---|---|---|
| Airline tweets | VADER | 0.46 | 44% | 49% | 63% |
| Airline tweets | Trained | 0.76 | 86% | 81% | 63% |
| Google Play | VADER | 0.50 | 45% | 72% | 80% |
| Google Play | Trained | 0.58 | 68% | 79% | 80% |

On Google Play, always saying "positive" scores 80% because 80% of reviews are positive, yet it catches no complaints.
That is why macro-F1 and complaints caught matter more than accuracy here.

**Real find:** 8 December 2016, Telegram. Sentiment fell from 0.51 to 0.21 in a day. The cause it surfaced was
Buddhist users protesting a "Modern Buddha" sticker pack.

## "Why not just send everything to GPT?"

- **Cost and speed**: the small model scores 22,000 reviews in seconds for free. The language model reads only the few that matter.
- **Trust**: shifts and percentages are calculated, so they can be checked and repeated. Language models are unreliable at arithmetic over thousands of rows.
- **Control**: confidence from a tested model decides what a person must see.

A language model may classify single reviews better, sarcasm especially. The fair test is to run one on the labelled tweets and compare.

## Limits

- Any brand can be searched, but small or local brands may have few posts. Then there are no charts, only web research.
- Names that are common words or shared by several companies can pull in unrelated posts.
- Hacker News is mostly people in tech, so its mood is not a customer survey.
- Hinglish and other Indian languages are scored poorly: the training reviews are mostly English.
- On the public site, each visitor gets 5 agent runs a day (25 in total) and a private approval queue that is cleared on restart.
- A shift needs at least 4 earlier days with 10+ reviews each, so small apps need several fetches over time.
- Free model plans may use what you send to improve their products. Do not use one with a company's private data.
