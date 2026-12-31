# AGENTS.md — Spend It Right

Persistent engineering invariants for AI coding agents working in this repo.

## Non-Negotiable Rules
1. **Zero leakage:** Never include `follower_count`, `price_band`, or any post-prediction-date data as ML model inputs (`backend/src/agents/influencer_intel.py`, `backend/src/agents/trend_scout.py`, `backend/src/evaluate_appendix.py`).
2. **Honesty first:** Report all losses, trade-offs, and exact observed test counts. Never hide or drop a negative ablation delta or losing cold-start slice.
3. **Never weaken tests:** Run `cd backend && pytest` and `cd frontend && npm run build` after changes and report exact output.
4. **Never commit secrets:** Keep `.env` files and API keys out of git, docs, logs, and submission zips.
5. **Hard rate-card constraints:** Every generated plan must enforce `>=4` creators (when pool permits), `<=2` mega (`>=1M` followers), `<=3` posts/creator, `<=35%` budget/creator, and `total_allocated <= budget`.
6. **Preserve UI polish:** Maintain the crisp editorial light fintech palette (`#F8FAFC` canvas, `#FFFFFF` cards, `#E2E8F0` hairlines, `#0F172A` ink, `#4F46E5` Indigo accent, `en-IN` INR formatting, `tabular-nums`).
7. **Submission zip cap:** Keep `spend_it_right_udgam27_submission.zip` strictly under `50 MB`.
8. **Single source of truth for eval metrics:** Any change to evaluation numbers must come from `backend/src/evaluate_appendix.py` / `reproduce.py`, never by editing `appendix_eval_results.json` directly. Always verify regenerated JSON matches README/PDF/report.
