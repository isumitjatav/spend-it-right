---
title: Spend It Right
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
# Spend It Right — EnCode · Live2.ai 2027

**Live App:** https://spend-it-right-nf00.onrender.com/  
**Demo Video (115s, 1080p):** [spend-it-right-gold.mp4 (Google Drive)](https://drive.google.com/file/d/13N2DI27AhbytUGOyJUbbpKubPsUSMDTS/view?usp=drivesdk)  
**6-Page Report:** [`report/spend_it_right_report.md`](report/spend_it_right_report.md) · [`report/spend_it_right_report.html`](report/spend_it_right_report.html) · [PDF Report](report/Spend%20It%20Right%20%E2%80%94%20EnCode%20%C2%B7%20Live2.ai%202027%20Report.pdf)  
**Base Freeze Tag:** `day12-freeze` (followed by transparent v2 integrity & modeling upgrade) · **Dataset Release:** [`data-v1`](https://github.com/isumitjatav/spend-it-right/releases/tag/data-v1)

Multi-agent AI system for **creator marketing budget allocation** built for **UDGAM '27 · EnCode (E-Cell, IIT Guwahati)** in association with **Live2.ai**.

Given a plain-language campaign brief and fixed budget (default `₹10,00,000`), three specialized ML agents evaluate creators and an uncertainty-aware Planner settles disagreements to return a grounded spending plan that a brand manager can question, live-edit (`"Cut budget to ₹6,00,000"`, `"Max 1 mega creator"`, `"Exclude @username"`), and approve.

## Verified Appendix Evaluation Scorecard (Zero Shortcuts, Zero Leakage)

All metrics below are generated reproducibly by `python reproduce.py --skip-download` ([`EVALUATION_REPORT.md`](EVALUATION_REPORT.md) & [`backend/data/appendix_eval_results.json`](backend/data/appendix_eval_results.json)):

| Appendix Benchmark (PDF pp. 12–16) | Our Result | Baseline(s) | Status |
| :--- | :--- | :--- | :---: |
| **Influencer Intel — Seen later posts** (`11,791` posts, `435` creators) | **`0.8438` MAE** (`+0.0382`, 95% CI `[+0.0278, +0.0490]`) | `0.8820` (usual = 0) | **CLEAR WIN** |
| **Influencer Intel — Unseen full history** (`1,481` posts, `48` creators) | **`0.7262` MAE** (`+0.0246`, 95% CI `[+0.0014, +0.0483]`) | `0.7508` (usual = 0) | **CLEAR WIN** |
| **Influencer Intel — Unseen 3-post cold start** (report only) | `0.7750` MAE (cov `78.66%`) | `0.7508` (usual = 0) | **REPORTED** |
| **80% Prediction Intervals (Split-CQR)** | **`79.32%` coverage** (seen `78.88%`, unseen `82.78%`), width **`2.5954`** | `2.8637` training `[p10, p90]` | **PASS (9.4% narrower)** |
| **Trend Scout** (5 weekly dates, frozen 200-topic pool) | **`3.60 / 10`** | `0.60 / 10` (last mo) · `2.00 / 10` (random) | **PASS (6× last-mo)** |
| **Campaign Auditor** (20 draws × 50 creators, 10 altered) | **`6.85 / 10`** (`spike 1.10/3`, `gap 2.55/3`, `swap 3.20/4`) | `1.60 / 10` (consecutive jump) | **PASS (4.3× baseline)** |
| **Spending Plan** (5 dates, real pre-date alterations, `126/170` caught) | **`15,798,459` views** | `10,304,995` (followers) · `15,679,687` (planner-only) | **PASS (`+53.3%` & `+0.8%`)** |

> **Prompted LLM Baseline (Verified, `200/200` HTTP 200, `100.0%` parsed, `$0.0230`):** Evaluated on `backend/data/llm_baseline_sample.json` (100 seen + 100 unseen, zero creator names) using **`agy/gemini-3.1-flash-lite`** via `backend/src/run_llm_baseline.py` ([`backend/data/llm_baseline_results.json`](backend/data/llm_baseline_results.json)):
> - **Seen (`n=100`):** Model `0.9050` vs LLM **`1.0026`** (**`+0.0976`**, 95% CI **`[+0.0234, +0.1706]`**, **CLEAR WIN**)
> - **Unseen (`n=100`):** Model `0.6355` vs LLM `0.6603` (`+0.0247`, 95% CI `[-0.0285, +0.0720]`, beats point MAE)
>
> Re-run with any key (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `OMNIROUTE_API_KEY`): `cd backend && python -m src.run_llm_baseline --model <MODEL_ID> --resume`.

## Architecture

| Agent | Question Answered | Deployed Method |
| :--- | :--- | :--- |
| **Trend Scout** | Which topics will grow over the next 4 weeks? | Supervised `HistGradientBoostingRegressor (0.90) + Ridge (0.10)` trained strictly on `10,476` pre-test rolling windows over a frozen 200-topic pool |
| **Influencer Intel** | How will this creator's next posts do vs. usual? | `HistGradientBoostingRegressor (0.70) + HuberRegressor (0.30)` (`42` leak-free numeric + `24` train-fit TF-IDF/SVD = `66` dims, blend weight locked via train-only 5-fold `GroupKFold`) + Split-CQR 80% calibration (`alpha=0.19`, `Q=+0.0974`) |
| **Campaign Auditor** | Can we trust this creator's numbers? | k-invariant boxcar quadratic-LLR spike detector (`×5` 2-week pulses), `p90/p95` cadence gap detector (`1/3` deleted stretches), continuous TF-IDF cosine topic-swap detector, and leave-self-out mid-p tail surprisal |
| **Planner + LLM Layer** | Who gets backed, how much, and why? | Risk-adjusted constrained solver (`0.65×median + 0.35×low80`), hard limits (`≥4` creators, `≤2` mega `≥1M`, `≤3` posts/creator, `≤35%` budget/creator), structured disagreement cards, live persisted budget/constraint edits, and provider-agnostic LLM with deterministic fallback |

## Dataset Source & Licence

- **Dataset:** **YouNiverse** (Ribeiro & West, EPFL dlab, ICWSM 2021) — [Zenodo 4650046](https://zenodo.org/records/4650046) (`10.5281/zenodo.4650046`) via [`matcav/youniverse`](https://huggingface.co/datasets/matcav/youniverse)
- **Licence:** **CC-BY-4.0** (public academic dataset; no unauthorized scraping)
- **Subset:** `500` creators (`50` held-out unseen, seed `42`), `120,502` videos (`2017-01-01` → `2019-10-17`; dense coverage ends `2019-10-03`), `4` of `5` price bands (`10k–49.9k`, `50k–249.9k`, `250k–999.9k`, `1M+`).
- See [`DATA_NOTE.md`](DATA_NOTE.md) for full provenance, split dates, known gaps, and the locked 50-creator unseen list.

## One-Command Reproduction

```powershell
python reproduce.py
# Or reuse local SQLite DB:
python reproduce.py --skip-download
```

Outputs `EVALUATION_REPORT.md`, `backend/data/appendix_eval_results.json`, `backend/data/llm_baseline_sample.json`, `backend/models/influencer_intel.pkl`, and `backend/models/trend_scout.pkl` in ~2.5 minutes.

## Running the Live Web App

**1. Backend API (`http://localhost:8000`)**
```powershell
cd backend
# Optional: set OPENROUTER_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

**2. Frontend UI (`http://localhost:5173`)**
```powershell
cd frontend
npm install
npm run dev
```

## Honesty & Limitations
- Past posts suggest what may work; they do not prove future campaign outcomes.
- On the 5 test dates, removing `Trend Scout` had `0` delta on the gaming headset brief due to sparse tag overlap, and removing `Influencer Intel` yielded `+339,298` more views (our 35% conformal floor trades ~2.1% raw upside for downside protection). Removing `Campaign Auditor` cost `−360,832` views.
- YouNiverse ends densely on `2019-10-03` (only 1 post exists in `2019-10-04..2019-10-17`).
- See [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md) for full details.
