# Appendix Evaluation & Ablation Report — Spend It Right (YouNiverse)

Generated: `2026-12-31T16:57:49.166404` | Backend DB: `spend_it_right_youniverse.db` | Seed: `42` | Zero-shortcut audit

> **Post-Freeze Integrity Fix Note:** This evaluation replaces an earlier shortcut in `evaluate_spending_plans` (which approximated auditor detection probabilistically) with **exact in-memory pre-plan-date alteration + real `CampaignAuditor` execution** per Appendix p. 15. It also fixes the `topic_trends` week-lag/truncation bug and documents the raw YouNiverse `2019-10-03` data cliff (only 1 video exists between `2019-10-04` and `2019-10-17`).

## 1. Influencer Intel (Pages 12–13, 16)
- **Model:** `hgbr (0.70) + huber (0.30)` (`66` leak-free features: `42` creator-agnostic numeric + `24` train-fit TF-IDF/SVD). `follower_count` and `price_band` **excluded**.
- **Blend weight selection:** 5-fold `GroupKFold` across training creators only (zero test/unseen peeking).
- **Conformal CQR calibration (tuning window, `alpha=0.19`):** `Q = +0.0974`
- **Raw coverage (seen, before CQR):** `75.08%`
- **Calibrated 80% coverage (final test, seen+unseen):** **`79.32%`** (target `75%–85%`: **PASS**)
- **Mean interval width:** `2.5954` vs. baseline `[p10, p90]` width `2.8637` (**NARROWER**)

| Slice | Posts | Creators | Model MAE | Usual Baseline MAE | Mean Improvement | 95% Bootstrap CI (1,000×) | Clear Win | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: | ---: |
| Seen (later posts) | 11,791 | 435 | `0.8438` | `0.8820` | `+0.0382` | `[+0.0278, +0.0490]` | YES | `78.88%` |
| Unseen (full history) | 1,481 | 48 | `0.7262` | `0.7508` | `+0.0246` | `[+0.0014, +0.0483]` | YES | `82.78%` |
| Unseen (3-post cold-start, report only) | 1,481 | 48 | `0.7750` | `0.7508` | `-0.0242` | `[-0.0576, +0.0022]` | NO | `78.66%` |

- **3-post cold-start shrinkage analysis (diagnostic only, not deployed in headline model):** Shrinking `0.1×model + 0.9×train_cat_median_lr` (zero `price_band`/unseen leakage) gives `0.7492` vs usual `0.7508` (95% CI `[-0.0014, +0.0045]`, clear win: **NO** — closes the gap to parity).

## 2. Trend Scout (Pages 14, 16)
- **Method:** `Supervised HGBR (0.90) + Ridge (0.10)` on a **fixed 200-topic pool** frozen strictly before `2019-08-29`.
- **Trend Scout:** **`3.60 / 10`**
- **Last month's fastest growers baseline:** `0.60 / 10` (beats: **YES**)
- **Random choice baseline:** `2.00 / 10` (beats: **YES**)

## 3. Campaign Auditor (Pages 14, 16)
20 random draws of 50 creators with 10 planted anomalies per draw (3 spikes ×5, 3 gaps 1/3, 4 topic swaps):
- **Campaign Auditor:** **`6.85 / 10`**
- **Consecutive-jump baseline:** `1.60 / 10`
- **Breakdown by anomaly type:** spike `1.10 / 3`, gap `2.55 / 3`, topic_swap `3.20 / 4`

## 4. Spending Plan & Per-Agent Ablation (Pages 15–16, Real Pre-Date Alterations)
Brief: **Budget Gaming Headset (YouNiverse)** | Budget: ₹10,00,000 per plan date (5 weekly dates, 20% altered pre-plan-date earning 0):

| Variant | Total Realized Views (5 Dates) | Budget on Altered Creators | Worst Date Views | Variant − Full |
| :--- | ---: | ---: | ---: | ---: |
| **Full Multi-Agent Plan** | **15,798,459** | **3.45%** (₹172,000) | **1,750,711** | — |
| Most-Followed Baseline | 10,304,995 | 12.40% (₹620,000) | 1,341,096 | -5,493,464 |
| Planner Baseline (No Agents) | 15,679,687 | 7.71% (₹384,000) | 1,730,675 | -118,772 |
| Ablation: − Trend Scout | 15,798,459 | 3.45% (₹172,000) | 1,750,711 | +0 |
| Ablation: − Influencer Intel | 16,137,757 | 1.29% (₹64,000) | 1,730,675 | +339,298 |
| Ablation: − Campaign Auditor | 15,437,627 | 6.67% (₹332,000) | 1,750,711 | -360,832 |

- **Honest ablation read:** Removing Campaign Auditor drops realized views by `360,832` and nearly doubles wasted spend on altered creators (`3.45%` → `6.67%`). Removing Influencer Intel gives higher top-line views (`+339,298`) and lower altered spend (`1.29%` vs `3.45%`) on these 5 dates while slightly lowering worst-date views (`1,730,675` vs `1,750,711`); Intel's validated contribution is its calibrated 80% Split-CQR intervals (`79.32%` coverage, `9.4%` narrower) and MAE wins on seen/unseen posts. On the frozen YouNiverse pool across the 5 weekly test dates, Trend Scout's top-20 predicted topics did not change the greedy top-ranked creator ordering under the rate-card caps. Reported honestly rather than artificially inflating the trend multiplier.
- Beats Most-Followed Baseline: **YES**
- Beats Planner Baseline: **YES**

### LLM Baseline (Pages 13, 16)
- **Model:** `agy/gemini-3.1-flash-lite` (via `omniroute`) | **Raw file:** `backend/data/llm_baseline_results.json`
- **Coverage & integrity:** `200 / 200` posts, **`100.0%` `parsed_ok_rate`**, total cost **`$0.023039`**.

| Split (n=100 each) | Model MAE | LLM MAE | Usual MAE | Model vs. LLM Improvement | 95% Bootstrap CI (1,000×) | Clear Win vs. LLM | Parsed OK |
| :--- | ---: | ---: | ---: | ---: | :--- | :---: | ---: |
| Seen (`test_seen`) | `0.9050` | `1.0026` | `0.8928` | **`+0.0976`** | `[+0.0234, +0.1706]` | YES | `100.0%` |
| Unseen (`test_unseen`) | `0.6355` | `0.6603` | `0.6465` | `+0.0247` | `[-0.0285, +0.0720]` | NO | `100.0%` |
