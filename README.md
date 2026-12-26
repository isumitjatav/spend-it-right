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
**6-Page Report:** [`report/spend_it_right_report.md`](report/spend_it_right_report.md) · [`report/spend_it_right_report.html`](report/spend_it_right_report.html) · [PDF (`1.8 MB`)](report/Spend%20It%20Right%20%E2%80%94%20EnCode%20%C2%B7%20Live2.ai%202027%20Report.pdf)  
**Freeze Tag:** `day12-freeze` · **Prebuilt Data & Model Release:** [`data-v1`](https://github.com/isumitjatav/spend-it-right/releases/tag/data-v1)

Multi-agent AI system for **creator marketing budget allocation** built for **UDGAM '27 · EnCode (E-Cell, IIT Guwahati)** in association with **Live2.ai**.

## Quick Links & Submission Assets

| Deliverable | Location |
| :--- | :--- |
| Live Web Prototype (dark glassmorphic UI) | [spend-it-right-nf00.onrender.com](https://spend-it-right-nf00.onrender.com/) |
| Demo Video (115s, 1080p) | [spend-it-right-gold.mp4 (Google Drive)](https://drive.google.com/file/d/13N2DI27AhbytUGOyJUbbpKubPsUSMDTS/view?usp=drivesdk) |
| 6-Page Technical Report | [`report/`](report/) (`spend_it_right_report.html`, `.md`, and exported `.pdf`) |
| Day 3 Data Note (CC-BY-4.0 YouNiverse) | [`DATA_NOTE.md`](DATA_NOTE.md) |
| Appendix Evaluation & Ablation Report | [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md) |
| Report Figures & Launch Video Renderer | [`scripts/generate_report_assets.py`](scripts/generate_report_assets.py), [`scripts/render_launch_video.py`](scripts/render_launch_video.py) |
| Prebuilt DB & Calibrated Model | [GitHub Release `data-v1`](https://github.com/isumitjatav/spend-it-right/releases/tag/data-v1) |

Given a campaign brief and a fixed budget (default `₹10,00,000`), three specialized agents evaluate creators and a Planner settles disagreements to produce an auditable spending plan a brand manager can question, adjust, and approve.

## Architecture

| Agent | Question Answered | Method |
| :--- | :--- | :--- |
| **Trend Scout** | Which topics will grow over the next 4 weeks? | Short-term 4-week momentum + EWMA over continuous weekly calendar grid (optional Prophet) |
| **Influencer Intel** | How will this creator's next posts perform vs. usual? | Trained quantile regression (`HistGradientBoosting` / optional `LightGBM`) with mean-reversion, cadence, train-fit TF-IDF/SVD features, and split-conformal CQR 80% intervals (zero `follower_count`/`price_band` leakage) |
| **Campaign Auditor** | Can we trust this creator's numbers? | MAD leave-window-out spike detection, creator-relative p95 gap detection, and TF-IDF cosine topic-swap detection |
| **Planner + LLM Layer** | Who gets backed, how much, and why? | Rate-card & constraint solver (`≥4` creators, `≤2` mega `≥1M`, `≤3` posts/creator, `≤35%` budget/creator), disagreement settlement, and provider-agnostic LLM (`OPENROUTER_API_KEY` / `GROQ_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY`) with deterministic offline fallback and cost/latency tracking |

## Dataset Source & Licence

- **Dataset:** **YouNiverse** (Ribeiro & West, EPFL dlab, ICWSM 2021)
- **Archive DOI:** [Zenodo 4650046](https://zenodo.org/records/4650046) (`10.5281/zenodo.4650046`)
- **Mirror:** [`matcav/youniverse`](https://huggingface.co/datasets/matcav/youniverse) (`df_channels_en` + first 10 shards of `yt_metadata_en`)
- **Licence:** **CC-BY-4.0** (non-gated public academic dataset; no unauthorized scraping)
- **Subset:** `500` creators (`50` held-out unseen, seed `42`), `120,502` videos (`2017-01-01` → `2019-10-17`), `4` of `5` price bands (`10k–49.9k`, `50k–249.9k`, `250k–999.9k`, `1M+`).
- See [`DATA_NOTE.md`](DATA_NOTE.md) for full provenance, split dates, known gaps, and the locked 50-creator unseen list.

## One-Command Reproduction

From the repository root (`spend_it_right/`):

```powershell
python reproduce.py
```

This downloads/ingests the YouNiverse subset, applies the locked calendar-date split, retrains `InfluencerIntel` with split-conformal CQR calibration, runs the full Appendix evaluation & ablation suite, and writes:
- `DATA_NOTE.md`
- `EVALUATION_REPORT.md`
- `backend/data/appendix_eval_results.json`
- `backend/data/llm_baseline_sample.json` (200 final-test posts, 100 seen / 100 unseen, no creator names)

If the SQLite database already exists locally, run:

```powershell
python reproduce.py --skip-download
```

## Running the Live Web App

**1. Backend API (`http://localhost:8000`)**
```powershell
cd backend
# Optional: set one of OPENROUTER_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY
python -m src.main run-api
```

**2. Frontend UI (`http://localhost:5173`)**
```powershell
cd frontend
npm install
npm run dev
```

## Why Spend It Right (vs. Alternatives)

- **Manual spreadsheets / follower-count ranking:** Often optimizes for vanity reach and ignores post-level diminishing returns. Spend It Right uses a zero-leakage calendar-date split to predict views + 80% Split-Conformal confidence intervals, delivering **+25.5% projected views** over the most-followed baseline across 5 test dates (**12,922,893 views**).
- **Generic LLM wrappers:** Can hallucinate creator stats or budgets. Here, ML does the math and the LLM only explains the locked plan—and falls back cleanly to deterministic `template-fallback` if API keys are absent.

## Roadmap

- Replace the 2017–2019 YouNiverse snapshot with live YouTube Data API ingestion for current creator signals.
- Expand tag/topic coverage beyond sparse historical tags to lift Trend Scout recall above `1.00 / 10`.

## Honesty & Limitations
Past posts suggest what may work; they do not prove future campaign outcomes. See [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md) for full baseline comparisons, 1,000× creator bootstrap confidence intervals, and per-agent ablations.
