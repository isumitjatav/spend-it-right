"""Run the official Appendix 200-post LLM Baseline (PDF pp. 13, 16).

Reads `backend/data/llm_baseline_sample.json` (100 seen + 100 unseen final-test posts,
NO creator names), runs a 1-call pre-flight test first (printing HTTP status/error loudly
if anything fails), prompts all 200 posts, and REFUSES to silently succeed if
`parsed_ok_rate < 0.90`.

Usage:
    # Set one of: GEMINI_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, OPENAI_API_KEY
    # Optional: LLM_MODEL=gemini-3.6-flash (or gemini-3.5-flash-lite / gpt-4o-mini)
    python -m src.run_llm_baseline
    python -m src.run_llm_baseline --diagnose     # test 1 call + list models only
    python -m src.run_llm_baseline --limit 10     # quick 10-post test
    python -m src.run_llm_baseline --sleep 0.25   # gentle pacing for free-tier RPM
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.llm import LLMClient

SYSTEM_PROMPT = (
    "You are predicting a YouTube video's views relative to the creator's usual views.\n"
    "Given the upload date, video title/caption, and the creator's 10 previous video view counts "
    "(oldest to newest, no creator name), predict ONLY the expected view count as a single integer.\n"
    'Output strictly JSON: {"predicted_views": <integer>} with no extra text.'
)


def parse_views(raw: str) -> Optional[float]:
    if not raw:
        return None
    # Strip markdown fences or leading/trailing commentary around a JSON object
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    for candidate in (cleaned,):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "predicted_views" in obj:
                val = float(str(obj["predicted_views"]).replace(",", "").strip())
                return max(0.0, val)
        except Exception:
            pass
    # Regex fallback for JSON snippet embedded in prose
    m = re.search(r'"predicted_views"\s*:\s*([\d,]+(?:\.\d+)?)', cleaned)
    if m:
        try:
            return max(0.0, float(m.group(1).replace(",", "")))
        except Exception:
            pass
    # Plain integer response fallback (only if the entire reply is basically a number)
    m_num = re.fullmatch(r"\s*([\d,]+(?:\.\d+)?)\s*", cleaned)
    if m_num:
        try:
            return max(0.0, float(m_num.group(1).replace(",", "")))
        except Exception:
            pass
    return None


def bootstrap_diff(eb: np.ndarray, em: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Post-level bootstrap 95% CI for (llm_MAE - model_MAE); positive = our model wins."""
    rng = np.random.default_rng(seed)
    diff = eb - em
    n = len(diff)
    if n == 0:
        return {"mean_improvement": 0.0, "ci_95_low": 0.0, "ci_95_high": 0.0, "clear_win": False}
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = diff[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean_improvement": float(diff.mean()),
        "ci_95_low": float(lo),
        "ci_95_high": float(hi),
        "clear_win": bool(lo > 0.0),
    }


def make_user_prompt(p: Dict[str, Any]) -> str:
    return (
        f"Date: {p['date']}\n"
        f"Caption: {p['caption']}\n"
        f"Earlier 10 results (views): {p['earlier_10_results']}\n"
        "Predict the view count for this post."
    )


def preflight_check(client: LLMClient, sample_post: Dict[str, Any], list_models: bool = False) -> Dict[str, Any]:
    """Run 1 real API test call and print exact HTTP status, error, and parsed output."""
    print(f"[preflight] provider={client.provider['name']} | model={client.model}")
    if list_models:
        listing = client.list_available_models()
        if listing["ok"]:
            flash_models = [m for m in listing["models"] if "flash" in m.lower() or "lite" in m.lower() or "gpt" in m.lower()]
            print(f"[preflight] available models ({len(listing['models'])} total); matching fast models: {flash_models[:15]}")
        else:
            print(f"[preflight] model listing failed (status={listing['status_code']}): {listing['error']}")

    res = client.complete(
        SYSTEM_PROMPT,
        make_user_prompt(sample_post),
        max_tokens=512,
        reasoning_effort="minimal",
        max_retries=4,
    )
    print(
        f"[preflight] status={res['status_code']} | used_fallback={res['used_fallback']} | "
        f"latency={res['latency_ms']}ms | cost=${res['cost_usd']:.6f}"
    )
    if res["used_fallback"] or not res["text"]:
        print(f"[preflight] RAW ERROR: {res['error']}", file=sys.stderr)
        # Helpfully show live available models on 404 / deprecated model errors
        if res["status_code"] in (400, 404):
            listing = client.list_available_models()
            if listing["ok"]:
                flash_models = [m for m in listing["models"] if "flash" in m.lower() or "lite" in m.lower()]
                print(
                    f"[preflight] TIP: Try re-running with --model <name>. Available Flash/Lite models for your key: {flash_models[:15]}",
                    file=sys.stderr,
                )
        raise SystemExit(
            f"Pre-flight API call FAILED for {client.provider['name']} / {client.model}: {res['error']}"
        )

    pv = parse_views(res["text"])
    print(f"[preflight] raw_response={res['text']!r} | parsed_views={pv}")
    if pv is None:
        raise SystemExit(f"Pre-flight response could not be parsed as view count: {res['text']!r}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Appendix 200-post LLM baseline")
    parser.add_argument("--input", default="data/llm_baseline_sample.json")
    parser.add_argument("--output", default="data/llm_baseline_results.json")
    parser.add_argument("--model", default=None, help="Override model ID (e.g., gemini-3.6-flash, gemini-3.5-flash-lite)")
    parser.add_argument("--limit", type=int, default=0, help="0 = all 200 posts")
    parser.add_argument("--min-parsed-rate", type=float, default=0.90, help="Fail loudly if parsed_ok_rate falls below this threshold")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay (seconds) between requests for rate-limit safety")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout per request in seconds")
    parser.add_argument("--resume", action="store_true", help="Resume from partial checkpoint file (<output>.ckpt.jsonl)")
    parser.add_argument("--diagnose", action="store_true", help="Run 1 pre-flight test call + list available models, then exit")
    args = parser.parse_args()

    client = LLMClient(timeout_s=args.timeout, model_override=args.model)
    if not client.provider:
        raise SystemExit(
            "No LLM API key found in environment or .env file. Set one of: "
            "GEMINI_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY."
        )

    with open(args.input, encoding="utf-8") as f:
        sample = json.load(f)

    posts = sample["posts"]
    if args.limit > 0:
        posts = posts[:args.limit]

    ckpt_path = Path(f"{args.output}.ckpt.jsonl")
    cached: Dict[int, Dict[str, Any]] = {}
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("parsed_ok"):
                    cached[int(rec["idx"])] = rec
            except Exception:
                continue
        print(f"[resume] Loaded {len(cached)} already-parsed posts from {ckpt_path}")

    # Always run 1-call pre-flight test (unless resuming with post 0 already cached)
    first_res = None
    if 0 not in cached:
        first_res = preflight_check(client, posts[0], list_models=args.diagnose)
    if args.diagnose:
        return

    print(f"Running LLM baseline on {len(posts)} posts using {client.provider['name']} / {client.model} ...")
    answers: List[Dict[str, Any]] = []
    total_cost = 0.0
    t0 = time.perf_counter()

    ckpt_file = open(ckpt_path, "a", encoding="utf-8")
    try:
        for idx, p in enumerate(posts):
            if idx in cached:
                rec = cached[idx]
                answers.append(rec)
                total_cost += float(rec.get("cost_usd", 0.0))
                continue

            if idx == 0 and first_res is not None:
                res = first_res
            else:
                if args.sleep > 0:
                    time.sleep(args.sleep)
                res = client.complete(
                    SYSTEM_PROMPT,
                    make_user_prompt(p),
                    max_tokens=512,
                    reasoning_effort="minimal",
                    max_retries=4,
                )

            pred_views = parse_views(res["text"]) if not res["used_fallback"] else None
            parsed_ok = pred_views is not None
            if not parsed_ok:
                pred_views = float(p["usual_result"])

            usual = float(p["usual_result"])
            actual_lr = float(p["actual_log_ratio"])
            pred_lr = float(np.log((pred_views + 1.0) / (usual + 1.0)))
            err_llm = abs(actual_lr - pred_lr)
            total_cost += float(res["cost_usd"])

            rec = {
                "idx": idx,
                "split": p["split"],
                "date": p["date"],
                "caption": p["caption"],
                "earlier_10_results": p["earlier_10_results"],
                "usual_result": usual,
                "actual_result": p["actual_result"],
                "actual_log_ratio": actual_lr,
                "status_code": res.get("status_code"),
                "error": res.get("error"),
                "cost_usd": float(res["cost_usd"]),
                "raw_llm_response": res["text"],
                "parsed_ok": parsed_ok,
                "llm_predicted_views": pred_views,
                "llm_predicted_log_ratio": pred_lr,
                "llm_abs_error": err_llm,
                "model_predicted_log_ratio": p.get("model_predicted_log_ratio"),
            }
            answers.append(rec)
            ckpt_file.write(json.dumps(rec) + "\n")
            ckpt_file.flush()

            if (idx + 1) % 25 == 0 or idx + 1 == len(posts):
                ok_so_far = float(np.mean([a["parsed_ok"] for a in answers]))
                print(
                    f"  [{idx + 1}/{len(posts)}] parsed_ok={ok_so_far:.1%} | "
                    f"running LLM MAE={np.mean([a['llm_abs_error'] for a in answers]):.4f} | "
                    f"cost=${total_cost:.4f}",
                    flush=True,
                )
    finally:
        ckpt_file.close()

    overall_parsed_rate = float(np.mean([a["parsed_ok"] for a in answers]))
    if overall_parsed_rate < args.min_parsed_rate:
        sample_errs = [a["error"] or a["raw_llm_response"] for a in answers if not a["parsed_ok"]][:5]
        raise SystemExit(
            f"FAILED LOUDLY: parsed_ok_rate={overall_parsed_rate:.2%} is below minimum "
            f"{args.min_parsed_rate:.2%}. Sample failures: {sample_errs}\n"
            f"Refusing to overwrite {args.output} with fallback usual_mae values."
        )

    summary: Dict[str, Any] = {}
    for split_key in ("test_seen", "test_unseen"):
        sub = [a for a in answers if a["split"] == split_key]
        if not sub:
            continue
        llm_err = np.array([a["llm_abs_error"] for a in sub])
        usual_err = np.array([abs(a["actual_log_ratio"]) for a in sub])
        entry: Dict[str, Any] = {
            "n_posts": len(sub),
            "llm_mae": float(llm_err.mean()),
            "usual_mae": float(usual_err.mean()),
            "parsed_ok_rate": float(np.mean([a["parsed_ok"] for a in sub])),
        }
        if all(a["model_predicted_log_ratio"] is not None for a in sub):
            model_err = np.array([abs(a["actual_log_ratio"] - a["model_predicted_log_ratio"]) for a in sub])
            entry["model_mae"] = float(model_err.mean())
            entry["model_vs_llm_bootstrap"] = bootstrap_diff(llm_err, model_err, n_boot=1000, seed=42)
        summary[split_key] = entry

    out_obj = {
        "generated_at": datetime.now().isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "model": client.model,
        "provider": client.provider["name"],
        "system_prompt": SYSTEM_PROMPT,
        "total_cost_usd": round(total_cost, 6),
        "n_posts": len(answers),
        "overall_parsed_ok_rate": overall_parsed_rate,
        "summary": summary,
        "answers": answers,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved verified LLM baseline results to {args.output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
