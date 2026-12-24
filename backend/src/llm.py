"""Provider-agnostic LLM client with cost/latency tracking & deterministic offline fallback.

Supports OpenAI-compatible APIs via environment variables (first found wins):
- OPENROUTER_API_KEY  (https://openrouter.ai/api/v1/chat/completions)
- GROQ_API_KEY        (https://api.groq.com/openai/v1/chat/completions)
- OPENAI_API_KEY      (https://api.openai.com/v1/chat/completions)
- GEMINI_API_KEY      (https://generativelanguage.googleapis.com/v1beta/openai/chat/completions)

Every call returns: {"text": str, "model": str, "cost_usd": float, "latency_ms": float, "used_fallback": bool}.
"""
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx

# Approximate USD per 1M tokens (input, output) for transparent cost reporting
PRICING_PER_1M: Dict[str, tuple] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gemini-2.0-flash": (0.10, 0.40),
    "template-fallback": (0.0, 0.0),
}


def detect_provider() -> Optional[Dict[str, str]]:
    if os.environ.get("OPENROUTER_API_KEY"):
        return {
            "name": "openrouter",
            "api_key": os.environ["OPENROUTER_API_KEY"],
            "base_url": "https://openrouter.ai/api/v1/chat/completions",
            "model": os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"),
        }
    if os.environ.get("GROQ_API_KEY"):
        return {
            "name": "groq",
            "api_key": os.environ["GROQ_API_KEY"],
            "base_url": "https://api.groq.com/openai/v1/chat/completions",
            "model": os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile"),
        }
    if os.environ.get("OPENAI_API_KEY"):
        return {
            "name": "openai",
            "api_key": os.environ["OPENAI_API_KEY"],
            "base_url": "https://api.openai.com/v1/chat/completions",
            "model": os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        }
    if os.environ.get("GEMINI_API_KEY"):
        return {
            "name": "gemini",
            "api_key": os.environ["GEMINI_API_KEY"],
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "model": os.environ.get("LLM_MODEL", "gemini-2.0-flash"),
        }
    return None


def _estimate_cost(model: str, in_tokens: int, out_tokens: int) -> float:
    p_in, p_out = PRICING_PER_1M.get(model, (0.15, 0.60))
    return round((in_tokens * p_in + out_tokens * p_out) / 1_000_000.0, 6)


class LLMClient:
    """Thin OpenAI-compatible client with strict fallback and cost accounting."""

    def __init__(self, timeout_s: float = 20.0):
        self.timeout_s = timeout_s
        self.provider = detect_provider()
        self.model = self.provider["model"] if self.provider else "template-fallback"

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not self.provider:
            return {
                "text": "",
                "model": "template-fallback",
                "cost_usd": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "used_fallback": True,
            }
        try:
            headers = {
                "Authorization": f"Bearer {self.provider['api_key']}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.provider["model"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": max_tokens,
            }
            with httpx.Client(timeout=self.timeout_s) as client:
                r = client.post(self.provider["base_url"], headers=headers, json=payload)
                r.raise_for_status()
                data = r.json()
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", len(system_prompt + user_prompt) // 4))
            out_tok = int(usage.get("completion_tokens", len(text) // 4))
            return {
                "text": text,
                "model": self.provider["model"],
                "cost_usd": _estimate_cost(self.provider["model"], in_tok, out_tok),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "used_fallback": False,
            }
        except Exception:
            return {
                "text": "",
                "model": f"{self.provider['model']}-fallback",
                "cost_usd": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "used_fallback": True,
            }

    def parse_brief(self, raw_text: str, default_budget: int = 1_000_000) -> Dict[str, Any]:
        """Turn a plain-language campaign brief into structured JSON fields."""
        sys_p = (
            "Extract a structured campaign brief as pure JSON with keys: "
            "name, brand, goal, audience, topics (list of lowercase keywords), "
            "avoid_topics (list of lowercase keywords), budget (integer INR). "
            "Do not invent facts not in the brief."
        )
        res = self.complete(sys_p, raw_text, max_tokens=300)
        if not res["used_fallback"] and res["text"]:
            try:
                cleaned = re.sub(r"^```json\s*|\s*```$", "", res["text"].strip())
                parsed = json.loads(cleaned)
                parsed["_llm_meta"] = {
                    "model": res["model"],
                    "cost_usd": res["cost_usd"],
                    "latency_ms": res["latency_ms"],
                }
                return parsed
            except Exception:
                pass

        # Deterministic offline parser
        low = raw_text.lower()
        nums = re.findall(r"(?:₹|rs\.?|inr)?\s*([\d,]+)", low)
        budget = default_budget
        for n in nums:
            val = int(n.replace(",", ""))
            if val >= 50_000:
                budget = val
                break
        known_topics = [
            "gaming", "tech", "review", "entertainment", "music", "vlog",
            "skincare", "beauty", "fitness", "cooking", "education", "comedy", "sports",
        ]
        topics = [t for t in known_topics if t in low] or ["gaming", "entertainment"]
        avoid = [t for t in ["violent", "adult", "medical", "nsfw", "extreme dieting"] if t in low]
        goal = "launch awareness" if "launch" in low or "awareness" in low else ("repeat purchase" if "repeat" in low else "reach")
        return {
            "name": raw_text.strip()[:60] or "Campaign Brief",
            "brand": "Brand",
            "goal": goal,
            "audience": raw_text.strip()[:160],
            "topics": topics,
            "avoid_topics": avoid,
            "budget": budget,
            "_llm_meta": {
                "model": res["model"],
                "cost_usd": res["cost_usd"],
                "latency_ms": res["latency_ms"],
            },
        }
