# Spend It Right — EnCode · Live2.ai 2027 Report

**Event:** UDGAM '27 · EnCode (E-Cell, IIT Guwahati) in association with Live2.ai  
**Live Prototype:** https://spend-it-right-nf00.onrender.com/  
**GitHub Repository:** https://github.com/isumitjatav/spend-it-right (tag `day12-freeze`)  
**Prebuilt Data & Model Release:** https://github.com/isumitjatav/spend-it-right/releases/tag/data-v1  

---

## Page 1 — Problem, System Design & Architecture

### The Problem
A brand manager has to commit creator budget before knowing which posts will work. Decisions often default to follower count and habit, sending money to large accounts with declining reach while missing smaller creators whose recent posts outperform their baseline.

**Spend It Right** takes a campaign brief and a fixed budget (`₹10,00,000` default) and returns an auditable spending plan: who to back, how many posts (`≤3`), expected views with an 80% range, rejected candidates with reasons, agent disagreements settled, and what new information would change the plan. A human approves the plan before money is spent.

### Multi-Agent Pipeline
- **Deterministic ML produces every number.** The language model never invents metrics; it only parses plain-language briefs, summarizes settled disagreements, and answers follow-ups (with a deterministic offline fallback when no API key is configured).
- **Trend Scout:** Computes short-term 4-week momentum + EWMA topic growth forecasts across a Monday-aligned weekly grid (optional Prophet fallback when installed).
- **Influencer Intel:** Predicts `log((views + 1) / (usual + 1))` using `HistGradientBoostingRegressor` (median + 10th/90th quantile models) with leak-free history, mean-reversion, cadence, and train-fit TF-IDF/SVD features, calibrated via split-conformal CQR.
- **Campaign Auditor:** Screens creator histories using MAD leave-window-out spike bursts, creator-relative p95 inter-arrival gap ratios, and TF-IDF cosine topic-drift distance.
- **Planner:** Enforces all rate-card limits (`≥4` creators, `≤2` mega `≥1M`, `≤3` posts/creator, `≤35%` budget/creator), down-weights only high-confidence anomalies (`anomaly_score > 0.75`), logs disagreements, and supports live budget re-plans.

![Spend It Right Multi-Agent System Architecture](../report_assets/fig1_architecture.png)

*Figure 1. Horizontal multi-agent pipeline over the YouNiverse SQLite data layer (`500` creators, `120,502` posts, `235,868` topic-week rows).*

---

## Page 2 — Data Provenance, Splits & Leakage Controls

### Source & Licence
- **Dataset:** YouNiverse — Large-Scale Channel and Video Metadata from English-Speaking YouTube (Ribeiro & West, EPFL dlab, ICWSM 2021).
- **Archive DOI:** `10.5281/zenodo.4650046` (https://zenodo.org/records/4650046)
- **Download Mirror:** https://huggingface.co/datasets/matcav/youniverse (`df_channels_en` + first 10 shards of `yt_metadata_en`)
- **Licence:** `CC-BY-4.0` (public academic dataset; no scraping; used only for this challenge).

### Subset Summary & Challenge Minimums
| Requirement | Minimum | Our Dataset |
| :--- | :--- | :--- |
| Creators | ≥ 300 | **500** (`50` unseen holdout, seed `42`) |
| Posts per creator | ≥ 40 | **≥ 40** (capped at 300 most recent in window) |
| History span | ≥ 12 months | **`2017-01-01` → `2019-10-17`** (`120,502` posts) |
| Tracked topic-week rows | ≥ 50 topics | **`235,868`** topic-week rows (`6,606` tags with ≥20 posts) |
| Price bands covered | ≥ 3 of 5 | **4 of 5** (Band 1: `157`, Band 2: `139`, Band 3: `125`, Band 4: `79`) |
| Result metric | 1 consistent metric | `views` (`view_count`) throughout |

### Calendar-Date Split & Snapshot Rules (Seed `42`)
Because YouNiverse was collected in a single crawl (`2019-11-23`), we follow the Appendix single-crawl rule and anchor 30 days earlier (`2019-10-24`):

| Split | Date Range | Posts |
| :--- | :--- | ---: |
| Training | `2017-01-01` → `2019-07-03` | `88,370` |
| Tuning (8 weeks, CQR calibration) | `2019-07-04` → `2019-08-28` | `17,473` |
| Final Test (last 8 weeks) | `2019-08-29` → `2019-10-24` | `14,659` |
| **Total** | `2017-01-01` → `2019-10-17` | **`120,502`** |

**Leakage controls:** `follower_count` (`subscribers_cc`) and `price_band` are excluded from all model inputs and used only for the rate card and most-followed baseline. Earlier posts require at least a 7-day buffer before the prediction date. TF-IDF + SVD (`24` components) is fit strictly on training-split text.

![YouNiverse Creator Tier and Category Distribution](../report_assets/fig4_data_overview.png)

*Figure 2. Creator distribution across 4 rate-card tiers (left) and top 10 content categories (right).*

---

## Page 3 — Modeling & Evaluation Method

### Feature Design (Influencer Intel)
`40` leak-free features per post:
- **16 numeric features:** trailing-10 log median/mean views, coefficient of variation, log-view std/IQR, `p25/p75` relative to median, **mean-reversion ratios** (`log(med10/med30)` and `log(med10/med60)`), median engagement rate (`likes / views`), upload cadence (`log_days_since_last`, `posts_last_28d`), 4-week growth ratio, category encoding, title length, and tag count.
- **24 text features:** `TfidfVectorizer(max_features=4000, ngram_range=(1, 2))` + `TruncatedSVD(n_components=24)` fit only on training-split titles and tags.

### Uncertainty Calibration (Split-CQR)
Base quantile models (`alpha = 0.10`, `0.90`) slightly under-covered on raw final-test posts (`76.12%` seen). Applying Split Conformalized Quantile Regression (CQR) strictly on the tuning window (`n = 14,849`, `alpha = 0.16`) yielded `Q = +0.1657`, shifting final-test 80% coverage to **`82.01%`** (inside `75%–85%`) with mean width **`2.8290`**, narrower than the training `[p10, p90]` baseline width **`2.8637`**.

### Campaign Auditor & Trend Scout
- **Campaign Auditor:** Leave-window-out MAD-normalized log-ratio spike detector, max inter-arrival gap vs. creator `p95` gap ratio (catches deleted 1/3 stretches), and TF-IDF cosine distance between the last 5 posts and the creator's prior centroid (catches topic swaps). Live plans only penalize `anomaly_score > 0.75` so natural upload hiatuses do not remove healthy creators.
- **Trend Scout:** Smooths weekly post counts per tag onto a Monday-aligned grid and blends 4-week momentum with EWMA (`(next_4w + 5) / (last_4w + 5)`).

### Known Data Gaps
1. Snapshot ends October 2019 (reflects historical YouTube dynamics).
2. Single-crawl view counts introduce cumulative-age bias between older and newer videos.
3. Band 0 (under 10k subscribers) is absent because YouNiverse filtered channels to `>10k`.
4. Comment/share/save counts are excluded from `yt_metadata_en`; engagement is approximated as `likes / views`.

---

## Page 4 — Results, Baselines & Ablation (`day12-freeze`)

### Summary Table
| Component | Slice / Setup | Our Score | Baseline | Status |
| :--- | :--- | ---: | :--- | :--- |
| **Influencer Intel** | Seen later posts (`11,791` posts, `435` creators) | **`0.8570` MAE** | `0.8820` (usual = 0) | **Clear win** (`+0.0249`, 95% CI `[+0.0111, +0.0382]`) |
| **Influencer Intel** | Unseen full history (`1,481` posts, `48` creators) | **`0.7420` MAE** | `0.7508` (usual = 0) | Beats point MAE (`+0.0088`, CI `[-0.0120, +0.0304]`) |
| **Influencer Intel** | Unseen 3-post cold-start (report only) | **`0.7850` MAE** | `0.7508` (usual = 0) | Reported honestly (`-0.0342`) |
| **80% Intervals** | Combined final test (seen + unseen) | **`82.01%` cov · `2.8290` width** | `2.8637` baseline width | **Pass** (75%–85% & narrower) |
| **Campaign Auditor** | 20 draws × 50 creators (10 altered each) | **`6.35 / 10`** | `1.60 / 10` (jump rule) | **Pass** (swap `4.00/4`, gap `2.20/3`, spike `0.15/3`) |
| **Trend Scout** | 5 weekly plan dates (top-10 in top 20%) | **`1.00 / 10`** | `4.60` (last mo) · `2.00` (rand) | Below baseline (see Page 6 error analysis) |
| **Spending Plan** | 5 weekly dates (`₹10L`/date, 20% altered = 0) | **`12,922,893` views** | `10,295,509` (followers) · `11,410,188` (planner) | **Pass (`+25.5%` & `+13.3%`)** |

### Per-Agent Ablation (5 Plan Dates, Total Realized Views)
| Plan Variant | Realized Views | Delta vs. Full |
| :--- | ---: | ---: |
| **Full Multi-Agent Plan** | **`12,922,893`** | — |
| Most-Followed Baseline | `10,295,509` | `+2,627,384` (`+25.5%`) |
| Planner Baseline (No Agents) | `11,410,188` | `+1,512,705` (`+13.3%`) |
| − Trend Scout | `12,922,893` | `0` (neutral on this brief) |
| − Influencer Intel | `12,155,369` | **`+767,524`** contributed by Intel |
| − Campaign Auditor | `11,712,409` | **`+1,210,484`** contributed by Auditor |

![Influencer Intel Accuracy and Spending Plan Ablation](../report_assets/fig3_model_performance.png)

*Figure 3. Influencer Intel MAE vs. usual-result baseline with conformal coverage annotation (left) and 5-date spending plan realized views across baselines and ablations (right).*

---

## Page 5 — Live Plans, Prototype & User Walkthrough

The live web prototype runs on Render (`https://spend-it-right-nf00.onrender.com/`) with a single Docker container serving both the FastAPI backend and built React/Vite frontend. Prebuilt data (`spend_it_right_youniverse.db`, `85.74 MB`) and model (`influencer_intel.pkl`, `3.65 MB`) are downloaded at build time from the `data-v1` GitHub Release—no training runs at container boot.

### Recorded Live Plans (`Budget Gaming Headset (YouNiverse)`, `2019-09-12`)
| Plan ID | Total Budget | Allocated | Status | Notes |
| :--- | ---: | ---: | :--- | :--- |
| **Plan #1** | `₹10,00,000` | **`₹9,20,000`** | `approved` | 17 creators; human approval recorded via `POST /plans/1/approve` |
| **Plan #2** | `₹10,00,000` | **`₹9,76,000`** | `draft` | Updated threshold (`anomaly_score > 0.75`); top pick `@JeromeASF` (`₹3,00,000`) |
| **Plan #3** | `₹10,00,000` | **`₹9,76,000`** | `draft` | Reproducible plan generation check |

![Budget Allocation Across Plan #2 and Plans #1-#3](../report_assets/fig2_budget_allocation.png)

*Figure 4. Top 10 creator allocations in Plan #2 with exact rupee spend and median projected views (left) and budget utilization across Plans #1, #2, and #3 (right).*

### Live UI Screenshots (Dark Glassmorphic UI)
![Live Render Dashboard](../report_assets/ui_dashboard.png)
*Live Dashboard on Render (`https://spend-it-right-nf00.onrender.com/`): dark glassmorphic UI with `500` creators, `120,502` posts, `235,868` tracked topics, campaign briefs, and animated budget utilization bars (`Plan #1` approved at `92%`, `Plans #2/#3` at `98%`).*

![Spending Plan #1 View](../report_assets/ui_plan1.png)
*Spending Plan #1 (`approved`): `₹9,20,000 / ₹10,00,000` (`92%` utilization bar), `17` creators, `488,643` expected views with low–med–high intervals, `14,268 ms`, `$0.0000` cost on `template-fallback`.*

---

## Page 6 — Error Analysis, Running Cost, Reproducibility & Disclosures

### Honest Error Analysis
1. **Trend Scout (`1.00 / 10` vs. `4.60 / 10` last-month baseline):** When we padded missing weeks with zeros on a Monday-aligned grid, sparse YouNiverse tag counts turned occasional quiet weeks into extreme momentum spikes that dominated the top 10. Before zero-padding, Trend Scout scored `3.00 / 10` (`6/10` and `9/10` on two dates). Fix for next version: smooth only high-volume topic clusters (≥50 posts/8 weeks) instead of raw sparse tags.
2. **Campaign Auditor Spike Recall (`0.15 / 3`):** On real YouTube channels, organic viral uploads create wide MAD scales, masking planted 5× two-week spikes while `topic_swap` (`4.00 / 4`) and `gap` (`2.20 / 3`) dominate the top-10 flag budget.
3. **Unseen 3-Post Cold Start (`0.7850` vs. `0.7508`):** With only 3 prior videos, variance and mean-reversion features are noisy. Full-history unseen inference (`0.7420`) beats the baseline point estimate, though the 48-creator cluster bootstrap CI still crosses zero.
4. **Past posts ≠ causal proof:** Historical YouNiverse views suggest what may work; they do not prove future campaign outcomes.

### Running Cost & Latency
| Mode | Model | Cost per Plan | Notes |
| :--- | :--- | ---: | :--- |
| Offline / Default (No API Key) | `template-fallback` | **`$0.0000`** | Deterministic grounded reasoning; used in Render demo |
| Optional Live LLM | `gpt-4o-mini` / `gemini-2.0-flash` | `~$0.0005 – $0.0015` | Enabled by setting `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` |

Typical end-to-end plan generation latency locally is `~14 s` (dominated by scanning `2,592` eligible topics in SQLite). Hosted on **Render Free tier (`512 MB RAM`)** with zero training inside the container.

### One-Command Reproduction
```powershell
git clone https://github.com/isumitjatav/spend-it-right.git
cd spend-it-right
git checkout day12-freeze
python reproduce.py
```
Outputs `DATA_NOTE.md`, `EVALUATION_REPORT.md`, `backend/data/appendix_eval_results.json`, and `backend/data/llm_baseline_sample.json` (200 final-test posts, 100 seen / 100 unseen, no creator names).

### Tools & Disclosures
- **Models & Libraries:** `scikit-learn` (`HistGradientBoostingRegressor`, `TfidfVectorizer`, `TruncatedSVD`), `numpy`, `pandas`, `scipy`, `sqlalchemy`, `fastapi`, `uvicorn`, `pyarrow`, `huggingface_hub`, `httpx`, `React`, `Vite`, `Tailwind CSS`, `matplotlib`, `Playwright`.
- **Dataset:** YouNiverse (`CC-BY-4.0`, `10.5281/zenodo.4650046`), mirrored via `matcav/youniverse`.
- **AI Coding Tools Used:** Claude and Antigravity (code scaffolding, debugging, evaluation harness, Docker setup, report assets).
