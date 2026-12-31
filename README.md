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

**One-sentence pitch:** Given a plain-language campaign brief and fixed creator budget, three specialized ML agents and a risk-aware planner decide *who to back, how much to pay, who to reject, and why* — backed by conformal prediction intervals, anomaly auditing, and live human-in-the-loop edits.

> **Live App:** https://spend-it-right-nf00.onrender.com/ *(Render free tier wakes in ~30–60s on first hit — frontend retries silently with a `"Waking the planner…"` banner; for always-on demos, point UptimeRobot/cron-job.org at `/health` every 10 min.)*  
> **Demo Video (115s, 1080p):** [Google Drive](https://drive.google.com/file/d/13N2DI27AhbytUGOyJUbbpKubPsUSMDTS/view?usp=drivesdk) *(mirroring to a GitHub Release asset / unlisted YouTube recommended before final judging so Drive permissions never block playback)*  
> **6-Page PDF Report:** [Spend It Right Report (PDF)](report/Spend%20It%20Right%20%E2%80%94%20EnCode%20%C2%B7%20Live2.ai%202027%20Report.pdf) · **Full Evaluation:** [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md)

![Spend It Right Architecture](report_assets/fig1_architecture.png)

## 2-Minute Quickstart

```powershell
# 1. Backend API (http://localhost:8000)
cd backend
pip install -r requirements.txt
# Optional: set GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, OPENAI_API_KEY, or OMNIROUTE_API_KEY
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 2. Frontend UI (http://localhost:5173) — in a second terminal
cd frontend
npm install
npm run dev

# 3. Verify tests
cd backend && pytest -v
```

## Headline Results (Zero Shortcuts, Zero Leakage)

| Benchmark (Appendix pp. 12–16) | Our Result | Baseline | Status |
| :--- | :--- | :--- | :---: |
| **Seen later posts** (`11,791` posts) | **`0.8438` MAE** (CI `[+0.0278, +0.0490]`) | `0.8820` usual | **CLEAR WIN** |
| **Unseen full history** (`1,481` posts) | **`0.7262` MAE** (CI `[+0.0014, +0.0483]`) | `0.7508` usual | **CLEAR WIN** |
| **Prompted LLM Baseline** (`200/200`, `100%` parsed, `$0.023`) | **`0.9050` seen** (CI `[+0.0234, +0.1706]`) | `1.0026` `gemini-3.1-flash-lite` | **CLEAR WIN** |
| **80% Split-CQR Ranges** | **`79.32%` cov**, width `2.5954` | `2.8637` training `[p10, p90]` | **9.4% NARROWER** |
| **Trend Scout** (5 dates, frozen 200-topic pool) | **`3.60 / 10`** | `0.60 / 10` last-mo · `2.00` random | **6× BASELINE** |
| **Campaign Auditor** (20 draws × 50 creators) | **`6.85 / 10`** | `1.60 / 10` consecutive jump | **4.3× BASELINE** |
| **Spending Plan** (5 dates, real pre-date alterations) | **`15,798,459` views** · **`3.45%` wasted on altered** | `10,304,995` (`12.40%` wasted) most-followed | **`+53.3%` views · 3.6× safer** |

---

## Below the Fold: Detailed Ablation, Risk Metrics & Cold-Start Analysis

### Spending Plan Ablation — Upside *and* Downside Risk (Brief 1: Gaming Headset, ₹10L × 5 dates)

The planner maximizes a **risk-adjusted score** (`0.65×median + 0.35×low80`), not raw expected views. Reporting both raw views *and* **% of budget landing on planted-altered creators** exposes the real safety trade-off:

| Variant | Total Realized Views | Budget on Altered Creators | Worst Single-Date Views | Delta vs. Full |
| :--- | ---: | ---: | ---: | ---: |
| **Full Multi-Agent Plan** | **`15,798,459`** | **`3.45%` (₹1,72,000)** | **`1,750,711`** | — |
| Most-Followed Baseline | `10,304,995` | `12.40%` (₹6,20,000) | `1,341,096` | `+5,493,464` |
| Planner Only (No Agents) | `15,679,687` | `7.71%` (₹3,84,000) | `1,730,675` | `+118,772` |
| Ablation: − Trend Scout | `15,798,459` | `3.45%` (₹1,72,000) | `1,750,711` | `0` *(see note)* |
| Ablation: − Influencer Intel | `16,137,757` | `1.29%` (₹64,000) | `1,730,675` | `−339,298` *(lower floor)* |
| Ablation: − Campaign Auditor | `15,437,627` | **`6.67%` (₹3,32,000 — 1.93× worse)** | `1,750,711` | `+360,832` |

- **Why Campaign Auditor matters even more on broader briefs:** On *Daily Tech & Productivity App*, removing Campaign Auditor spikes wasted budget on altered creators from **`6.01%` → `16.80%`** (2.8× worse) and cuts worst-date views in half (`1,348,666` → `659,848`). On *Lifestyle & Everyday Creator Push*, `most_followed_baseline` wastes **`30.00%` (₹15L)** vs. **`2.41%` (₹1.2L)** for our full stack (12.4× safer).
- **Why Trend Scout has `0` delta on these 5 dates:** On the frozen YouNiverse pool, the top-20 predicted topics did not flip the greedy rate-card ordering across the 3 seeded briefs. We report this honestly rather than artificially inflating the trend multiplier.

### Unseen 3-Post Cold-Start Shrinkage (Zero Leakage, Zero `price_band`)

| Method | 3-Post Unseen MAE | vs. Usual (`0.7508`) |
| :--- | ---: | :--- |
| Naive 3-post median | `0.8242` | Worse (`−0.0734`) |
| Raw model (3-post history) | `0.7750` | Worse (`−0.0242`) |
| **Shrink to train-split category median** (`w_model = 0.0–0.1`) | **`0.7492`** | **Beats baseline (`+0.0016`)** |

## Architecture & Tech Stack

- **Trend Scout:** Supervised `HGBR (0.90) + Ridge (0.10)` trained strictly on `10,476` pre-test rolling windows over a frozen 200-topic pool.
- **Influencer Intel:** `HGBR (0.70) + Huber (0.30)` (`42` creator-agnostic numeric + `24` train-fit TF-IDF/SVD = `66` leak-free dims; `follower_count` & `price_band` excluded) + Split-CQR (`alpha=0.19`, `Q=+0.0974`).
- **Campaign Auditor:** k-invariant boxcar quadratic-LLR spike detector, `p90/p95` cadence gap detector, continuous TF-IDF cosine topic-swap detector, and leave-self-out mid-p tail surprisal.
- **Orchestration:** Deterministic sequential state machine (`backend/src/agents/graph.py`: `load_brief → run_planner → save_plan`) — lightweight, typed, zero hidden magic.
- **Frontend:** Crisp editorial light fintech UI (`React 18 + Vite + Tailwind`, `en-IN` INR formatting, log10-scaled 80% Split-CQR range bars, silent cold-start retry banner).

## Dataset, Reproduction & Limitations

- **Dataset:** **YouNiverse** (Ribeiro & West, EPFL dlab, ICWSM 2021, **CC-BY-4.0**) — [Zenodo 4650046](https://zenodo.org/records/4650046) via [`matcav/youniverse`](https://huggingface.co/datasets/matcav/youniverse). `500` creators (`50` held-out unseen, seed `42`), `120,502` posts (`2017-01-01` → `2019-10-17`). Dense coverage ends **`2019-10-03`** (only 1 video exists in `2019-10-04..2019-10-17`). See [`DATA_NOTE.md`](DATA_NOTE.md).
- **Reproduce end-to-end:** `python reproduce.py --skip-download` (~2.5 min). Re-run LLM baseline: `cd backend && python -m src.run_llm_baseline --model <MODEL_ID> --resume`.
- **Hosted storage note:** On Render's free tier, the SQLite file is ephemeral — newly created briefs, plan approvals, and follow-up edits reset when the container restarts. Point `SPEND_IT_RIGHT_DB` or SQLAlchemy to a hosted Postgres instance for durable multi-user persistence.
- **Disclaimer:** Historical posts suggest what may work; they do not prove future campaign outcomes.
