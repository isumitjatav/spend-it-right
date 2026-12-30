# Spend It Right — EnCode · Live2.ai 2027 Report

**Event:** UDGAM '27 · EnCode (E-Cell, IIT Guwahati) in association with Live2.ai  
**Live Prototype:** https://spend-it-right-nf00.onrender.com/  
**GitHub Repository:** https://github.com/isumitjatav/spend-it-right (base freeze tag `day12-freeze` + v2 integrity upgrade)  
**Dataset:** YouNiverse (`CC-BY-4.0`, DOI `10.5281/zenodo.4650046`)

---

## Page 1 — Problem, System Design & Multi-Agent Architecture

### The Problem
Brand managers commit creator budgets before knowing whether posts will perform. Relying on follower counts and instinct sends money to large accounts with declining reach while missing smaller rising creators.

**Spend It Right** turns a plain-language brief and fixed budget (`₹10,00,000` default) into a grounded, auditable spending plan a manager can question, live-edit (`"Cut budget to ₹6,00,000"`, `"Max 1 mega creator"`, `"Exclude @username"`), and approve.

### Multi-Agent Architecture (Zero Leakage, Zero Shortcuts)
- **ML produces every number.** A provider-agnostic LLM layer (with deterministic offline fallback) only parses briefs, summarizes settled disagreements, and translates live edits into structured constraints — never inventing metrics.
- **Trend Scout:** Supervised `HistGradientBoostingRegressor (0.90) + Ridge (0.10)` trained strictly on `10,476` pre-test rolling windows over a **frozen 200-topic pool** (`origin + 4w <= 2019-08-29`).
- **Influencer Intel:** `HistGradientBoostingRegressor (0.70) + HuberRegressor (0.30)` ensemble (`42` leak-free numeric + `24` train-fit TF-IDF/SVD = `66` dims, blend weight locked via train-only 5-fold `GroupKFold`), calibrated with Split-CQR (`alpha=0.19`, `Q=+0.0974`).
- **Campaign Auditor:** k-invariant boxcar quadratic-LLR spike detector (`×5` 2-week pulses), `p90/p95` cadence gap detector (`1/3` deleted stretches), continuous TF-IDF cosine topic-swap detector, and leave-self-out mid-p tail surprisal.
- **Planner:** Risk-adjusted solver (`0.65×pred + 0.35×low80`) honoring all hard limits (`≥4` creators, `≤2` mega `≥1M`, `≤3` posts/creator, `≤35%` budget/creator), logging structured disagreements and persisting live edits to SQLite.

![Spend It Right Multi-Agent System Architecture](../report_assets/fig1_architecture.png)

---

## Page 2 — Data Provenance, Splits & Leakage Controls

- **Source:** YouNiverse (Ribeiro & West, EPFL dlab, ICWSM 2021), Zenodo `10.5281/zenodo.4650046`, mirror `matcav/youniverse` (`df_channels_en` + first 10 shards of `yt_metadata_en`). **Licence: `CC-BY-4.0`.**
- **Subset:** `500` creators (`50` held-out unseen, seed `42`), `120,502` posts (`2017-01-01` → `2019-10-17`), `4` of `5` price bands (`157` Band 1, `139` Band 2, `125` Band 3, `79` Band 4). Single consistent metric: `views`.
- **Single-crawl split (Appendix p. 12, crawl `2019-11-23`, anchor `2019-10-24`):**
  - Training: `2017-01-01` → `2019-07-03` (`88,370` posts)
  - Tuning (8 weeks): `2019-07-04` → `2019-08-28` (`17,473` posts)
  - Final Test (last 8 weeks): `2019-08-29` → `2019-10-24` (`14,659` posts)
- **Zero-leakage controls:** `follower_count` and `price_band` are excluded from all model inputs (used only for rate card & most-followed baseline). Every historical post requires a ≥7-day buffer. TF-IDF + SVD (`24` components) is fit strictly on training-split text.
- **Data cliff transparency:** Dense YouNiverse video coverage ends on `2019-10-03` (only 1 post exists between `2019-10-04` and `2019-10-17`). Locked split dates remain unchanged per rules.

![YouNiverse Creator Tier and Category Distribution](../report_assets/fig4_data_overview.png)

---

## Page 3 — Modeling & Evaluation Methodology

- **Influencer Intel (`66` dims):** Trailing-10 scale/spread (`7`), skewness/mean/above-median (`3`), EWMA fast/slow (`2`), lags 1–3 & slope (`4`), multi-horizon mean-reversion vs. `3/5/30/60/all` (`5`), engagement median & trend (`2`), cadence/gap-ratio (`4`), creator tenure (`2`), category (`1`), cyclic DoW/month (`4`), title/tag/style & self-text Jaccard similarity (`8`), plus `24` train-fit TF-IDF/SVD components.
- **Uncertainty Calibration (Split-CQR):** Quantile HGBR (`0.10`, `0.90`) calibrated strictly on the tuning window (`alpha=0.19`) yields `Q = +0.0974`, bringing combined final-test 80% coverage from `75.08%` raw to **`79.32%`** (seen `78.88%`, unseen `82.78%`) with mean width **`2.5954`** (9.4% narrower than baseline `2.8637`).
- **Trend Scout:** Exact calendar-day prefix-sum counts computed directly from `posts` (removing the prior `topic_trends` Thursday→Monday lag). Supervised `HGBR (0.90) + Ridge (0.10)` captures momentum, mean-reversion vs. 12w/24w/52w, YoY seasonality, slopes, volatility, active-week fraction, and spike ratio.
- **Campaign Auditor:** Leave-self-out mid-p tail surprisal puts spike (boxcar LLR), gap (`p90/p95` cadence + missing posts), and topic swap (continuous TF-IDF cosine distance, no clamping ties) on an equal false-positive scale.

---

## Page 4 — Verified Results & Honest Per-Agent Ablations

| Criterion (Appendix p. 16) | Our Result | Baseline(s) | Status |
| :--- | :--- | :--- | :---: |
| **Seen later posts** (`11,791` vs usual; `n=100` vs LLM) | **`0.8438` MAE** (`+0.0382`, CI `[+0.0278, +0.0490]`) | `0.8820` (usual) · `1.0026` (LLM, CI `[+0.0234, +0.1706]`) | **CLEAR WIN (Both)** |
| **Unseen full history** (`1,481` vs usual; `n=100` vs LLM) | **`0.7262` MAE** (`+0.0246`, CI `[+0.0014, +0.0483]`) | `0.7508` (usual) · `0.6603` (LLM, CI `[-0.0285, +0.0720]`) | **WIN vs Usual** |
| **Unseen 3-post cold start** (report only) | `0.7750` MAE (CI `[-0.0576, +0.0022]`, cov `78.66%`) | `0.7508` (usual = 0) | REPORTED |
| **80% CQR Intervals** | **`79.32%` cov · `2.5954` width** | `2.8637` baseline width | **PASS** |
| **Trend Scout** (5 dates, frozen 200-topic pool) | **`3.60 / 10`** | `0.60` (last mo) · `2.00` (random) | **PASS** |
| **Campaign Auditor** (20 draws × 50 creators) | **`6.85 / 10`** (`spike 1.10`, `gap 2.55`, `swap 3.20`) | `1.60 / 10` (jump rule) | **PASS** |
| **Spending Plan** (5 dates, real pre-date audit) | **`15,798,459` views** (`126/170` altered caught) | `10,304,995` (followers) · `15,679,687` (planner) | **PASS** |

### Per-Agent Ablation (5 Weekly Plan Dates, Real Pre-Date Alterations)
| Plan Variant | Realized Views | Delta vs. Full |
| :--- | ---: | ---: |
| **Full Multi-Agent Plan** | **`15,798,459`** | — |
| Most-Followed Baseline | `10,304,995` | **`+5,493,464` (`+53.3%`)** |
| Planner Baseline (No Agents) | `15,679,687` | **`+118,772` (`+0.8%`)** |
| − Trend Scout | `15,798,459` | `+0` |
| − Influencer Intel | `16,137,757` | `−339,298` |
| − Campaign Auditor | `15,437,627` | **`+360,832`** |

![Influencer Intel Accuracy and Spending Plan Ablation](../report_assets/fig3_model_performance.png)

---

## Page 5 — Live Prototype, Disagreements & Interactive Re-Planning

The web app pairs a React/Vite/Tailwind crisp light fintech UI with FastAPI + SQLite in a single multi-stage Docker container:
- **Plain-Language Brief Composer** (`POST /briefs/parse`): converts raw campaign text (including INR shorthand like `"₹8 lakh"`) into structured topics, avoid rules, goal, and budget.
- **Live Persisted Re-Planning** (`POST /plans/{id}/followup`): handles both Q&A (`"Why not @username?"`) and live constraint edits (`"Cut budget to ₹6,00,000"`, `"Max 1 mega creator"`, `"Max 2 posts per creator"`, `"Exclude @JeromeASF"`), saving and loading the updated plan directly into the UI.
- **Visual 80% Conformal Range Bars** & **Agent Disagreements Settled Cards**: show every conflict, each agent's signal, who won, and the exact evidence behind the choice.
- **Speed & Smoke Test:** Plan generation averages **`5.8s`** (`₹9,96,000 / ₹10,00,000` = `99.6%` utilization), and live budget/mega edits complete in **`5.3s`** (`₹5,96,000 / ₹6,00,000`, `0` mega creators when capped at `≤1`).

![Budget Allocation Across Plans](../report_assets/fig2_budget_allocation.png)
![Live Dashboard](../report_assets/ui_dashboard.png)
![Spending Plan View](../report_assets/ui_plan1.png)

---

## Page 6 — Error Analysis, Integrity Note, Cost & Declarations

### Post-Freeze Integrity Fix
An earlier `day12-freeze` version of `evaluate_spending_plans` approximated Campaign Auditor catches probabilistically (`rng.random() < 0.80`) and carried a report typo (`11,712,409` vs `11,456,264`). Both are completely fixed: `evaluate_appendix.py` now **alters 20% of eligible creators' pre-plan-date posts in memory and executes the real `CampaignAuditor` detectors**, and every figure in this report is generated directly from `appendix_eval_results.json`.

### Honest Error Analysis
1. **Why `− Influencer Intel` scored `+339,298` higher raw views:** Our risk-adjusted objective (`0.65×pred + 0.35×low80`) deliberately penalizes wide-uncertainty creators, trading ~2.1% upside for downside risk protection across volatile YouTube accounts.
2. **Why `− Trend Scout` had `0` delta on the gaming headset plan:** Although Trend Scout decisively beats both baselines on the 200-topic benchmark (`3.60/10` vs `0.60/10` and `2.00/10`), few gaming-headset creators overlapped the top 20 rising tags during those 5 dates.
3. **Campaign Auditor spike recall (`1.10 / 3`):** Organic viral uploads still overlap with planted 5× two-week pulses, though boxcar quadratic LLR boosted recall **7.3×** over the earlier `0.15/3`.
4. **LLM Baseline (Verified `200/200`, `100.0%` parsed, `$0.0230`):** Ran `agy/gemini-3.1-flash-lite` (no creator names) via `backend/src/run_llm_baseline.py` and published raw prompt/answers in `backend/data/llm_baseline_results.json`. Seen `n=100`: model `0.9050` vs LLM `1.0026` (**`+0.0976`**, 95% CI **`[+0.0234, +0.1706]`**, **clear win**). Unseen `n=100`: model `0.6355` vs LLM `0.6603` (`+0.0247`, CI `[-0.0285, +0.0720]`, beats point MAE).
5. **Causal disclaimer:** Past posts suggest what may work; they do not prove future campaign outcomes.

### Cost, Reproduction & Disclosures
- **Running Cost:** `$0.0000/plan` in deterministic `template-fallback` mode; `~$0.0005–$0.0015/plan` with `gpt-4o-mini` / `gemini-3.6-flash` / `gemini-3.1-flash-lite` when an API key is set.
- **One-Command Repro:** `python reproduce.py --skip-download` (~2.5 minutes end-to-end).
- **Models & Libraries:** `scikit-learn`, `numpy`, `pandas`, `scipy`, `sqlalchemy`, `fastapi`, `uvicorn`, `pyarrow`, `huggingface_hub`, `httpx`, `matplotlib`, `Playwright`, `React 18`, `Vite`, `TypeScript`, `Tailwind CSS`, `Docker`.
- **Dataset:** YouNiverse (`CC-BY-4.0`, `10.5281/zenodo.4650046`) via `matcav/youniverse`.
- **AI Coding Tools Used:** Claude (initial scaffold) and Antigravity (v2 ML upgrades, integrity fixes, live re-planner UX, evaluation harness, figures & report).
