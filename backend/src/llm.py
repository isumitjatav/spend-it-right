"""Provider-agnostic LLM client with error reporting, retry, cost tracking & explicit fallback.

Supports OpenAI-compatible APIs via environment variables (first found wins):
- OPENROUTER_API_KEY  (https://openrouter.ai/api/v1/chat/completions)
- GROQ_API_KEY        (https://api.groq.com/openai/v1/chat/completions)
- OPENAI_API_KEY      (https://api.openai.com/v1/chat/completions)
- GEMINI_API_KEY      (https://generativelanguage.googleapis.com/v1beta/openai/chat/completions)

Automatically loads `.env` (if present) via `python-dotenv`.
Every `complete()` call returns:
  {"text": str, "model": str, "cost_usd": float, "latency_ms": float,
   "used_fallback": bool, "status_code": Optional[int], "error": Optional[str]}.
"""
import json
import logging
import os
import re
import time
from typing import Any, Dict, Optional

import httpx

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

# Approximate USD per 1M tokens (input, output) for transparent cost reporting.
# Note: gemini-2.0-flash was shut down on 2026-06-01; default Gemini model is now gemini-3.6-flash.
PRICING_PER_1M: Dict[str, tuple] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "agy/gemini-3.1-flash-lite": (0.10, 0.40),
    "agy/gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "template-fallback": (0.0, 0.0),
}


def detect_provider() -> Optional[Dict[str, str]]:
    if os.environ.get("LLM_BASE_URL") and (os.environ.get("LLM_API_KEY") or os.environ.get("OMNIROUTE_API_KEY")):
        base = os.environ["LLM_BASE_URL"].rstrip("/")
        if not base.endswith("/chat/completions"):
            base = f"{base}/chat/completions"
        models_url = base.removesuffix("/chat/completions") + "/models"
        return {
            "name": "custom-openai-compat",
            "api_key": os.environ.get("LLM_API_KEY") or os.environ["OMNIROUTE_API_KEY"],
            "base_url": base,
            "models_url": models_url,
            "model": os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"),
        }
    if os.environ.get("OMNIROUTE_API_KEY"):
        base = os.environ.get("OMNIROUTE_BASE_URL", "http://localhost:20128/v1").rstrip("/")
        if not base.endswith("/chat/completions"):
            base = f"{base}/chat/completions"
        models_url = base.removesuffix("/chat/completions") + "/models"
        return {
            "name": "omniroute",
            "api_key": os.environ["OMNIROUTE_API_KEY"],
            "base_url": base,
            "models_url": models_url,
            "model": os.environ.get("LLM_MODEL", "auto"),
        }
    if os.environ.get("OPENROUTER_API_KEY"):
        return {
            "name": "openrouter",
            "api_key": os.environ["OPENROUTER_API_KEY"],
            "base_url": "https://openrouter.ai/api/v1/chat/completions",
            "models_url": "https://openrouter.ai/api/v1/models",
            "model": os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"),
        }
    if os.environ.get("GROQ_API_KEY"):
        return {
            "name": "groq",
            "api_key": os.environ["GROQ_API_KEY"],
            "base_url": "https://api.groq.com/openai/v1/chat/completions",
            "models_url": "https://api.groq.com/openai/v1/models",
            "model": os.environ.get("LLM_MODEL", "openai/gpt-oss-20b"),
        }
    if os.environ.get("OPENAI_API_KEY"):
        return {
            "name": "openai",
            "api_key": os.environ["OPENAI_API_KEY"],
            "base_url": "https://api.openai.com/v1/chat/completions",
            "models_url": "https://api.openai.com/v1/models",
            "model": os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        }
    if os.environ.get("GEMINI_API_KEY"):
        return {
            "name": "gemini",
            "api_key": os.environ["GEMINI_API_KEY"],
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "models_url": "https://generativelanguage.googleapis.com/v1beta/openai/models",
            "model": os.environ.get("LLM_MODEL", "gemini-3.6-flash"),
        }
    return None


def _estimate_cost(model: str, in_tokens: int, out_tokens: int) -> float:
    p_in, p_out = PRICING_PER_1M.get(model, (0.30, 1.00))
    return round((in_tokens * p_in + out_tokens * p_out) / 1_000_000.0, 6)


class LLMClient:
    """Thin OpenAI-compatible client with transparent error reporting, retries & cost accounting."""

    def __init__(self, timeout_s: float = 30.0, model_override: Optional[str] = None):
        self.timeout_s = timeout_s
        self.provider = detect_provider()
        if self.provider and model_override:
            self.provider = dict(self.provider)
            self.provider["model"] = model_override
        self.model = self.provider["model"] if self.provider else "template-fallback"

    def list_available_models(self) -> Dict[str, Any]:
        """List available model IDs from the active provider (never prints API key)."""
        if not self.provider:
            return {"ok": False, "status_code": None, "models": [], "error": "No LLM API key configured"}
        try:
            headers = {"Authorization": f"Bearer {self.provider['api_key']}"}
            with httpx.Client(timeout=self.timeout_s) as client:
                r = client.get(self.provider["models_url"], headers=headers)
            if r.status_code != 200:
                return {
                    "ok": False,
                    "status_code": r.status_code,
                    "models": [],
                    "error": r.text[:500],
                }
            data = r.json()
            ids = [
                str(m.get("id", "")).removeprefix("models/")
                for m in data.get("data", [])
                if m.get("id")
            ]
            return {"ok": True, "status_code": 200, "models": ids, "error": None}
        except Exception as exc:
            return {"ok": False, "status_code": None, "models": [], "error": f"{type(exc).__name__}: {exc}"}

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.1,
        max_retries: int = 3,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not self.provider:
            return {
                "text": "",
                "model": "template-fallback",
                "cost_usd": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "used_fallback": True,
                "status_code": None,
                "error": "No LLM API key configured in environment",
            }

        headers = {
            "Authorization": f"Bearer {self.provider['api_key']}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.provider["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Gemini 3.x thinking models share max_tokens between reasoning and output.
        if reasoning_effort and self.provider["name"] == "gemini":
            payload["reasoning_effort"] = reasoning_effort

        last_status: Optional[int] = None
        last_error: str = ""
        for attempt in range(max_retries):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    r = client.post(self.provider["base_url"], headers=headers, json=payload)
                last_status = r.status_code
                if r.status_code == 429 or r.status_code >= 500:
                    last_error = f"HTTP {r.status_code}: {r.text[:400]}"
                    if attempt < max_retries - 1:
                        wait_s = min(30.0, 2.0 * (2 ** attempt))
                        logger.warning(f"LLM {r.status_code} (attempt {attempt + 1}/{max_retries}); retrying in {wait_s:.1f}s")
                        time.sleep(wait_s)
                        continue
                    break
                if r.status_code != 200:
                    last_error = f"HTTP {r.status_code}: {r.text[:600]}"
                    logger.warning(f"LLM call failed: {last_error}")
                    break

                data = r.json()
                choices = data.get("choices") or []
                if not choices:
                    last_error = f"HTTP 200 but empty choices: {json.dumps(data)[:400]}"
                    break
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                if isinstance(content, list):
                    text = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict)).strip()
                else:
                    text = str(content or "").strip()

                if not text:
                    finish_reason = choices[0].get("finish_reason")
                    last_error = f"HTTP 200 but empty content (finish_reason={finish_reason}): {json.dumps(msg)[:300]}"
                    if attempt < max_retries - 1:
                        payload["max_tokens"] = max(int(payload["max_tokens"]) * 2, 512)
                        continue
                    break

                usage = data.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens", len(system_prompt + user_prompt) // 4))
                out_tok = int(usage.get("completion_tokens", len(text) // 4))
                return {
                    "text": text,
                    "model": self.provider["model"],
                    "cost_usd": _estimate_cost(self.provider["model"], in_tok, out_tok),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "used_fallback": False,
                    "status_code": 200,
                    "error": None,
                }
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                break

        logger.warning(f"LLM fallback triggered for model={self.provider['model']}: {last_error}")
        return {
            "text": "",
            "model": f"{self.provider['model']}-fallback",
            "cost_usd": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "used_fallback": True,
            "status_code": last_status,
            "error": last_error,
        }

    def parse_brief(self, raw_text: str, default_budget: int = 1_000_000) -> Dict[str, Any]:
        """Turn a plain-language campaign brief into structured JSON fields."""
        sys_p = (
            "Extract a structured campaign brief as pure JSON with keys: "
            "name, brand, goal, audience, topics (list of lowercase keywords), "
            "avoid_topics (list of lowercase keywords), budget (integer INR). "
            "Convert shorthand like '6 lakh' or '6L' to 600000. Do not invent facts."
        )
        res = self.complete(sys_p, raw_text, max_tokens=512, reasoning_effort="low")
        if not res["used_fallback"] and res["text"]:
            try:
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", res["text"].strip())
                parsed = json.loads(cleaned)
                parsed["_llm_meta"] = {
                    "model": res["model"],
                    "cost_usd": res["cost_usd"],
                    "latency_ms": res["latency_ms"],
                }
                return parsed
            except Exception:
                pass

        low = raw_text.lower()
        budget = default_budget
        m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b", low)
        if m_lakh:
            val = int(round(float(m_lakh.group(1)) * 100_000))
            if val >= 50_000:
                budget = val
        else:
            for n in re.findall(r"(?:₹|rs\.?|inr)?\s*([\d,]+)", low):
                val = int(n.replace(",", ""))
                if val >= 50_000:
                    budget = val
                    break

        known_topics = [
            "gaming", "gameplay", "esports", "walkthrough", "tech", "technology", "review",
            "entertainment", "music", "vlog", "skincare", "beauty", "fitness", "cooking",
            "education", "comedy", "sports", "lifestyle", "tutorial", "how to", "howto",
            "science & technology", "people & blogs",
        ]
        topics = [t for t in known_topics if t in low] or ["gaming", "entertainment"]

        avoid = []
        avoid_match = re.search(r"avoid\s+([^.;\n]+)", low)
        if avoid_match:
            seg = avoid_match.group(1)
            for kw in ["violent", "violence", "adult", "medical", "nsfw", "extreme dieting", "gambling", "alcohol"]:
                if kw in seg:
                    avoid.append(kw)
        if not avoid:
            avoid = [t for t in ["violent", "adult", "medical", "nsfw", "extreme dieting"] if t in low]

        goal = (
            "launch awareness"
            if ("launch" in low or "awareness" in low)
            else ("repeat purchase" if "repeat" in low else "reach")
        )
        first_sentence = re.split(r"[.\n]", raw_text.strip())[0].strip()
        name = (first_sentence[:55] + ("…" if len(first_sentence) > 55 else "")) if first_sentence else "Campaign Brief"
        brand_m = re.search(r"(?:brand|for)\s+([A-Z][A-Za-z0-9]+)", raw_text)
        brand = brand_m.group(1) if brand_m else "Brand"

        return {
            "name": name,
            "brand": brand,
            "goal": goal,
            "audience": raw_text.strip()[:180],
            "topics": topics,
            "avoid_topics": avoid,
            "budget": budget,
            "_llm_meta": {
                "model": res["model"],
                "cost_usd": res["cost_usd"],
                "latency_ms": res["latency_ms"],
                "error": res.get("error"),
            },
        }

    def parse_constraint_edit(self, question: str) -> Dict[str, Any]:
        """Parse plain-language budget/limit/exclusion edits from a brand manager."""
        edits: Dict[str, Any] = {}
        q = question.strip()
        low = q.lower()

        if any(w in low for w in ("budget", "spend", "cap to", "cut to", "reduce to", "set to", "lower to", "increase to")):
            m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b", low)
            if m_lakh:
                val = int(round(float(m_lakh.group(1)) * 100_000))
                if val >= 20_000:
                    edits["budget"] = val
            else:
                for n in re.findall(r"(?:₹|rs\.?|inr)?\s*([\d,]+)", low):
                    raw = n.replace(",", "")
                    if not raw.isdigit():
                        continue
                    val = int(raw)
                    if val >= 20_000:
                        edits["budget"] = val
                        break

        if any(w in low for w in ("mega", "1m", "1,000,000", "million")):
            if re.search(r"\b(?:no|zero|0)\s+(?:mega|1m|million)", low):
                edits["max_mega"] = 0
            else:
                m_mega = re.search(r"(?:max|at most|limit|only|cap(?:\s+at)?)\s*(\d+)\s*(?:mega|creator|account|1m|million)", low)
                if m_mega:
                    edits["max_mega"] = max(0, min(2, int(m_mega.group(1))))

        m_posts = re.search(r"(?:max|at most|only|limit|no more than|cap(?:\s+at)?)\s*(\d+)\s*post", low)
        if m_posts:
            edits["max_posts_per_creator"] = max(1, min(3, int(m_posts.group(1))))

        m_pct = re.search(r"(?:max|at most|cap(?:\s+at)?|no more than|limit)\s*(\d{1,2})\s*%", low)
        if m_pct:
            pct = int(m_pct.group(1))
            if 5 <= pct <= 35:
                edits["max_budget_share"] = pct / 100.0
            elif pct > 35:
                edits["max_budget_share"] = 0.35

        if any(w in low for w in ("exclude", "remove", "drop", "skip", "don't use", "dont use", "without")):
            handles = re.findall(r"@([A-Za-z0-9_.\-]+)", q)
            if handles:
                edits["exclude_usernames"] = [h.lower() for h in handles]

        if (
            not edits
            and self.provider
            and any(w in low for w in ("change", "update", "cut", "limit", "cap", "remove", "exclude", "restrict", "budget"))
        ):
            res = self.complete(
                "Extract constraint edits as pure JSON with any present keys among: "
                "budget (int INR), max_mega (int 0-2), max_posts_per_creator (int 1-3), "
                "max_budget_share (float 0.05-0.35), exclude_usernames (list of strings without @). "
                "Return {} if this is a question rather than an edit.",
                q,
                max_tokens=256,
                reasoning_effort="low",
            )
            if not res["used_fallback"] and res["text"]:
                try:
                    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", res["text"].strip())
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict):
                        for k in ("budget", "max_mega", "max_posts_per_creator", "max_budget_share", "exclude_usernames"):
                            if k in parsed and parsed[k] is not None:
                                val = parsed[k]
                                if k == "max_mega":
                                    val = max(0, min(2, int(val)))
                                elif k == "max_posts_per_creator":
                                    val = max(1, min(3, int(val)))
                                elif k == "max_budget_share":
                                    val = max(0.05, min(0.35, float(val)))
                                edits[k] = val
                except Exception:
                    pass

        return edits
