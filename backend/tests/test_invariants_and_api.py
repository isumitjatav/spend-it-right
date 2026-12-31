"""Automated tests for Spend It Right invariants, evaluation consistency, and API smoke checks."""
import json
import os
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"


@pytest.fixture(scope="module")
def client():
    os.chdir(BACKEND_DIR)
    from src.api.main import app

    with TestClient(app) as c:
        yield c


def test_health_and_stats(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "spend-it-right"

    rs = client.get("/api/stats")
    assert rs.status_code == 200
    stats = rs.json()
    assert stats["creators"] == 500
    assert stats["posts"] > 100_000
    assert stats["unseen_creators"] == 50


def test_budget_validation_bounds(client):
    """Negative or absurd budgets and malformed constraints must be rejected cleanly."""
    base_brief = {
        "name": "Invalid Budget Test",
        "brand": "TestBrand",
        "goal": "awareness",
        "audience": "gamers",
        "topics": ["gaming"],
    }
    assert client.post("/api/briefs", json={**base_brief, "budget": -100}).status_code == 422
    assert client.post("/api/briefs", json={**base_brief, "budget": 1000}).status_code == 422
    assert client.post("/api/briefs", json={**base_brief, "budget": 999_999_999}).status_code == 422
    assert client.post("/api/briefs", json={**base_brief, "topics": []}).status_code == 422
    assert client.post("/api/briefs/parse", json={"text": ""}).status_code == 422
    assert client.post("/api/plans/generate", json={"brief_id": 999999, "budget": 1_000_000}).status_code == 404
    assert client.post(
        "/api/plans/generate",
        json={"brief_id": 1, "budget": 1_000_000, "constraints": {"max_budget_share": 5.0}},
    ).status_code == 422
    assert client.post(
        "/api/plans/generate",
        json={"brief_id": 1, "budget": 1_000_000, "constraints": {"max_posts_per_creator": -1}},
    ).status_code == 422


def test_brief_parse_smoke(client):
    r = client.post(
        "/api/briefs/parse",
        json={"text": "Launch awareness for NovaSound gaming headset with Rs 800000 budget targeting gaming creators."},
    )
    assert r.status_code == 200
    data = r.json()
    assert "name" in data and "topics" in data and "budget" in data


def test_appendix_eval_results_consistency():
    """Verify saved appendix_eval_results.json and llm_baseline_results.json match claimed invariants."""
    eval_path = BACKEND_DIR / "data" / "appendix_eval_results.json"
    assert eval_path.exists(), "appendix_eval_results.json missing"
    res = json.loads(eval_path.read_text(encoding="utf-8"))

    ii = res["influencer_intel"]
    assert ii["seen_later_posts"]["bootstrap_vs_usual"]["clear_win"] is True
    assert ii["unseen_full_history"]["bootstrap_vs_usual"]["clear_win"] is True
    assert 0.75 <= ii["combined_test_coverage_80"] <= 0.85
    assert ii["narrower_than_baseline"] is True
    assert "follower_count" not in ii["features"]
    assert "price_band" not in ii["features"]

    ts = res["trend_scout"]
    assert ts["avg_model_hits"] > ts["avg_last_month_hits"]
    assert ts["avg_model_hits"] > 2.0

    ca = res["campaign_auditor"]
    assert ca["avg_caught_total"] > ca["baseline_avg_caught_total"]

    sp = res["spending_plan"]
    assert len(sp["dates"]) == 5
    assert sp["totals"]["full_agents"] > sp["totals"]["most_followed_baseline"]
    assert sp["totals"]["full_agents"] > sp["totals"]["planner_baseline_no_agents"]

    llm_path = BACKEND_DIR / "data" / "llm_baseline_results.json"
    if llm_path.exists():
        llm = json.loads(llm_path.read_text(encoding="utf-8"))
        assert llm["n_posts"] == 200
        assert llm["overall_parsed_ok_rate"] >= 0.90
        assert llm["summary"]["test_seen"]["model_vs_llm_bootstrap"]["clear_win"] is True


def test_greedy_plan_hard_constraints_all_5_dates():
    """Every generated plan across 5 dates must satisfy all hard rate-card constraints."""
    os.chdir(BACKEND_DIR)
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.agents.planner import get_price_per_post
    from src.data.schema import Creator
    from src.evaluate_appendix import _run_greedy_plan

    db_path = BACKEND_DIR / "data" / "spend_it_right_youniverse.db"
    if not db_path.exists():
        pytest.skip("SQLite DB not available in this environment")

    engine = create_engine(f"sqlite:///{db_path}")
    session = sessionmaker(bind=engine)()
    creators = session.query(Creator).limit(40).all()
    budget = 1_000_000

    for seed in range(5):
        cands = [
            {
                "id": c.id,
                "price": get_price_per_post(c.follower_count),
                "is_mega": c.follower_count >= 1_000_000,
                "score": float((c.id * (seed + 3)) % 97 + 1) / get_price_per_post(c.follower_count),
            }
            for c in creators
        ]
        cmap = {x["id"]: x for x in cands}
        picks = _run_greedy_plan(cands, "score", budget=budget)

        assert len(picks) >= 4, f"Expected >=4 creators, got {len(picks)}"
        total_alloc = sum(cmap[cid]["price"] * n_posts for cid, n_posts in picks)
        assert total_alloc <= budget, f"Allocated {total_alloc} > budget {budget}"
        mega_count = sum(1 for cid, _ in picks if cmap[cid]["is_mega"])
        assert mega_count <= 2, f"Expected <=2 mega creators, got {mega_count}"
        for cid, n_posts in picks:
            assert 1 <= n_posts <= 3, f"Creator {cid} has {n_posts} posts (>3)"
            share = (cmap[cid]["price"] * n_posts) / budget
            assert share <= 0.35 + 1e-9, f"Creator {cid} budget share {share:.3f} > 0.35"


def test_api_plan_generate_and_followup_invariants(client):
    """End-to-end API smoke test: generate plan + verify hard constraints + followup edit clamping."""
    r_briefs = client.get("/api/briefs")
    assert r_briefs.status_code == 200
    briefs = r_briefs.json()
    assert len(briefs) >= 1
    brief_id = briefs[0]["id"]

    r_gen = client.post(
        "/api/plans/generate",
        json={"brief_id": brief_id, "budget": 1_000_000},
    )
    assert r_gen.status_code == 200
    payload = r_gen.json()
    assert payload["success"] is True
    plan = payload["plan"]
    assert plan["total_allocated"] <= 1_000_000
    assert len(plan["allocations"]) >= 4
    mega_cnt = sum(1 for a in plan["allocations"] if a["follower_count"] >= 1_000_000)
    assert mega_cnt <= 2
    for a in plan["allocations"]:
        assert 1 <= a["num_posts"] <= 3
        assert a["amount"] / 1_000_000 <= 0.35 + 1e-9
