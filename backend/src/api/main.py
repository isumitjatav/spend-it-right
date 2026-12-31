"""FastAPI backend for Spend It Right."""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.agents.graph import persist_plan_output, run_plan_generation, serialize_plan_output
from src.data.schema import (
    Base, CampaignBrief, Creator, PlanAllocation, Post, SpendingPlan, TopicTrend
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.makedirs("data", exist_ok=True)
DB_PATH = os.environ.get("SPEND_IT_RIGHT_DB", "data/spend_it_right_youniverse.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)

DEFAULT_PLAN_DATE = datetime(2019, 9, 12)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Spend It Right API")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Spend It Right API",
    description="Multi-agent system for creator marketing budget allocation",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://spend-it-right-nf00.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def strip_api_prefix(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        request.scope["path"] = request.url.path[4:] or "/"
    return await call_next(request)


class BriefCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    brand: str = Field(..., min_length=1, max_length=120)
    goal: str = Field(..., min_length=1, max_length=120)
    audience: str = Field(..., min_length=1, max_length=500)
    topics: List[str] = Field(..., min_length=1, max_length=30)
    avoid_topics: List[str] = Field(default_factory=list, max_length=30)
    budget: int = Field(default=1_000_000, ge=50_000, le=10_000_000)


class BriefResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    brand: str
    goal: str
    audience: str
    topics: List[str]
    avoid_topics: List[str]
    budget: int
    created_at: datetime


class PlanConstraints(BaseModel):
    min_creators: int = Field(default=4, ge=1, le=20)
    max_mega: int = Field(default=2, ge=0, le=20)
    max_posts_per_creator: int = Field(default=3, ge=1, le=10)
    max_budget_share: float = Field(default=0.35, gt=0.0, le=1.0)
    exclude_usernames: List[str] = Field(default_factory=list, max_length=50)


class PlanRequest(BaseModel):
    brief_id: int
    plan_date: Optional[datetime] = None
    budget: Optional[int] = Field(default=None, ge=50_000, le=10_000_000)
    constraints: Optional[PlanConstraints] = None


class PlanResponse(BaseModel):
    success: bool
    plan: Optional[dict] = None
    error: Optional[str] = None


class FollowupRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class ParseBriefRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "spend-it-right",
        "default_plan_date": DEFAULT_PLAN_DATE.strftime("%Y-%m-%d"),
    }


@app.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    return {
        "creators": db.query(Creator).count(),
        "posts": db.query(Post).count(),
        "topics": db.query(TopicTrend).count(),
        "unseen_creators": db.query(Creator).filter(Creator.is_unseen == True).count(),
        "categories": [r[0] for r in db.query(Creator.category).distinct().all()],
        "platforms": [r[0] for r in db.query(Creator.platform).distinct().all()],
        "default_plan_date": DEFAULT_PLAN_DATE.strftime("%Y-%m-%d"),
        "model_stack": {
            "trend_scout": "Supervised HGBR + Ridge (frozen pre-test pool)",
            "influencer_intel": "HGBR + Huber ensemble (66 leak-free dims) + Split-CQR",
            "campaign_auditor": "Boxcar LLR spike + p90/p95 gap + TF-IDF topic-swap",
        },
    }


@app.post("/briefs/parse")
def parse_brief_text(body: ParseBriefRequest):
    from src.llm import LLMClient
    return LLMClient().parse_brief(body.text)


@app.get("/evaluation")
def get_evaluation():
    eval_path = "data/appendix_eval_results.json"
    if not os.path.exists(eval_path):
        raise HTTPException(status_code=404, detail="Evaluation results not found")
    with open(eval_path, encoding="utf-8") as f:
        return json.load(f)


def _parse_json_list(val: Optional[str]) -> List[str]:
    if not val:
        return []
    if isinstance(val, list):
        return val
    try:
        parsed = json.loads(val)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return [t.strip() for t in str(val).split(",") if t.strip()]


def _serialize_brief(b: CampaignBrief) -> dict:
    return {
        "id": b.id,
        "name": b.name,
        "brand": b.brand or "",
        "goal": b.goal or "",
        "audience": b.audience or "",
        "topics": _parse_json_list(b.topics),
        "avoid_topics": _parse_json_list(b.avoid_topics),
        "budget": b.budget,
        "created_at": b.created_at,
    }


def _load_json(raw, default):
    if not raw:
        return default
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default


def _serialize_db_plan(plan: SpendingPlan, db: Session) -> dict:
    allocations = db.query(PlanAllocation).filter(PlanAllocation.plan_id == plan.id).order_by(PlanAllocation.rank).all()
    agent_outputs = _load_json(plan.agent_outputs, {})
    disagreements = agent_outputs.get("disagreements", []) if isinstance(agent_outputs, dict) else []
    constraints = agent_outputs.get("constraints", {}) if isinstance(agent_outputs, dict) else {}
    rejected_creators = _load_json(plan.rejected_creators, [])
    what_would_change = _load_json(plan.what_would_change, [])

    alloc_out = []
    for a in allocations:
        c = db.query(Creator).filter(Creator.id == a.creator_id).first()
        alloc_out.append({
            "creator_id": a.creator_id,
            "username": c.username if c else f"creator_{a.creator_id}",
            "category": c.category if c else "unknown",
            "follower_count": c.follower_count if c else 0,
            "num_posts": a.num_posts,
            "amount": a.amount,
            "expected_low": a.expected_low,
            "expected_high": a.expected_high,
            "expected_median": a.expected_median,
            "rank": a.rank,
            "reasoning": a.rejection_reason,
        })

    return {
        "id": plan.id,
        "brief_id": plan.brief_id,
        "plan_date": plan.plan_date,
        "total_budget": plan.total_budget,
        "allocated_budget": plan.allocated_budget,
        "total_allocated": plan.allocated_budget,
        "status": plan.status,
        "reasoning": plan.reasoning or "",
        "agent_outputs": agent_outputs,
        "agent_contributions": agent_outputs,
        "disagreements": disagreements,
        "constraints": constraints,
        "rejected_creators": rejected_creators,
        "what_would_change": what_would_change,
        "llm_cost_usd": plan.llm_cost_usd or 0.0,
        "llm_model": plan.llm_model or "template-fallback",
        "latency_ms": plan.latency_ms or 0.0,
        "allocations": alloc_out,
    }


@app.post("/briefs", response_model=BriefResponse)
def create_brief(brief: BriefCreate, db: Session = Depends(get_db)):
    db_brief = CampaignBrief(
        name=brief.name,
        brand=brief.brand,
        goal=brief.goal,
        audience=brief.audience,
        topics=json.dumps(brief.topics),
        avoid_topics=json.dumps(brief.avoid_topics),
        budget=brief.budget,
    )
    db.add(db_brief)
    db.commit()
    db.refresh(db_brief)
    return _serialize_brief(db_brief)


@app.get("/briefs", response_model=List[BriefResponse])
def list_briefs(db: Session = Depends(get_db)):
    return [_serialize_brief(b) for b in db.query(CampaignBrief).order_by(CampaignBrief.created_at.desc()).all()]


@app.get("/briefs/{brief_id}", response_model=BriefResponse)
def get_brief(brief_id: int, db: Session = Depends(get_db)):
    brief = db.query(CampaignBrief).filter(CampaignBrief.id == brief_id).first()
    if not brief:
        raise HTTPException(status_code=404, detail="Brief not found")
    return _serialize_brief(brief)


@app.post("/plans/generate", response_model=PlanResponse)
def generate_plan(request: PlanRequest, db: Session = Depends(get_db)):
    brief = db.query(CampaignBrief).filter(CampaignBrief.id == request.brief_id).first()
    if not brief:
        raise HTTPException(status_code=404, detail="Brief not found")
    plan_date = request.plan_date or DEFAULT_PLAN_DATE
    result = run_plan_generation(
        brief_id=request.brief_id,
        plan_date=plan_date,
        budget=request.budget,
        constraints=request.constraints.model_dump() if request.constraints else None,
        session=db,
    )
    if not result["success"]:
        raise HTTPException(status_code=500, detail=result["error"])
    return PlanResponse(success=True, plan=result["plan"])


@app.get("/plans/{plan_id}")
def get_plan(plan_id: int, db: Session = Depends(get_db)):
    plan = db.query(SpendingPlan).filter(SpendingPlan.id == plan_id).first()
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")
    return _serialize_db_plan(plan, db)


@app.post("/plans/{plan_id}/approve")
def approve_plan(plan_id: int, db: Session = Depends(get_db)):
    plan = db.query(SpendingPlan).filter(SpendingPlan.id == plan_id).first()
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")
    plan.status = "approved"
    db.commit()
    return {"id": plan.id, "status": plan.status}


@app.get("/plans")
def list_plans(brief_id: Optional[int] = None, db: Session = Depends(get_db)):
    query = db.query(SpendingPlan)
    if brief_id:
        query = query.filter(SpendingPlan.brief_id == brief_id)
    plans = query.order_by(SpendingPlan.created_at.desc()).limit(20).all()
    return [
        {
            "id": p.id,
            "brief_id": p.brief_id,
            "plan_date": p.plan_date,
            "total_budget": p.total_budget,
            "allocated_budget": p.allocated_budget,
            "status": p.status,
            "created_at": p.created_at,
        }
        for p in plans
    ]


@app.post("/plans/{plan_id}/followup")
def ask_followup(plan_id: int, body: FollowupRequest, db: Session = Depends(get_db)):
    plan = db.query(SpendingPlan).filter(SpendingPlan.id == plan_id).first()
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")
    brief = db.query(CampaignBrief).filter(CampaignBrief.id == plan.brief_id).first()
    if not brief:
        raise HTTPException(status_code=404, detail="Associated brief not found")

    from src.agents.campaign_auditor import create_campaign_auditor_agent
    from src.agents.influencer_intel import create_influencer_intel_agent
    from src.agents.planner import create_planner_agent
    from src.agents.trend_scout import create_trend_scout_agent

    scout = create_trend_scout_agent(db)
    intel = create_influencer_intel_agent(db)
    auditor = create_campaign_auditor_agent(db)
    planner = create_planner_agent(db, scout, intel, auditor)

    agent_outputs = _load_json(plan.agent_outputs, {})
    plan_obj = SimpleNamespace(
        allocations=[
            {
                "creator_id": a.creator_id,
                "num_posts": a.num_posts,
                "amount": a.amount,
                "expected_low": a.expected_low,
                "expected_high": a.expected_high,
                "expected_median": a.expected_median,
                "rank": a.rank,
                "reasoning": a.rejection_reason,
            }
            for a in db.query(PlanAllocation).filter(PlanAllocation.plan_id == plan_id).order_by(PlanAllocation.rank).all()
        ],
        total_allocated=plan.allocated_budget,
        budget=plan.total_budget,
        rejected_creators=_load_json(plan.rejected_creators, []),
        what_would_change=_load_json(plan.what_would_change, []),
        disagreements=agent_outputs.get("disagreements", []) if isinstance(agent_outputs, dict) else [],
        reasoning=plan.reasoning or "",
        agent_contributions=agent_outputs,
    )

    t0 = time.perf_counter()
    answer, updated_plan_output = planner.answer_followup(brief, plan_obj, body.question, plan.plan_date)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    updated_serialized = None
    if updated_plan_output is not None:
        new_db_plan = persist_plan_output(db, plan.brief_id, plan.plan_date, updated_plan_output, latency_ms)
        updated_serialized = serialize_plan_output(
            db, new_db_plan.id, plan.brief_id, plan.plan_date, updated_plan_output, status="draft", latency_ms=latency_ms
        )

    return {
        "question": body.question,
        "answer": answer,
        "updated_plan": updated_serialized,
    }


@app.get("/creators")
def list_creators(
    category: Optional[str] = None,
    min_followers: Optional[int] = Query(default=None, ge=0),
    max_followers: Optional[int] = Query(default=None, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    query = db.query(Creator)
    if category:
        query = query.filter(Creator.category == category)
    if min_followers:
        query = query.filter(Creator.follower_count >= min_followers)
    if max_followers:
        query = query.filter(Creator.follower_count <= max_followers)
    creators = query.offset(offset).limit(limit).all()
    return [
        {
            "id": c.id,
            "username": c.username,
            "display_name": c.display_name,
            "platform": c.platform,
            "follower_count": c.follower_count,
            "category": c.category,
            "price_band": c.price_band,
            "is_unseen": c.is_unseen,
        }
        for c in creators
    ]


@app.get("/trends")
def get_trends(topic: Optional[str] = None, weeks: int = Query(default=8, ge=1, le=52), db: Session = Depends(get_db)):
    cutoff = DEFAULT_PLAN_DATE - timedelta(weeks=weeks)
    query = db.query(TopicTrend).filter(TopicTrend.week_start >= cutoff, TopicTrend.week_start <= DEFAULT_PLAN_DATE)
    if topic:
        query = query.filter(TopicTrend.topic.ilike(f"%{topic}%"))
    trends = query.order_by(TopicTrend.week_start.desc()).limit(100).all()
    return [
        {
            "topic": t.topic,
            "topic_type": t.topic_type,
            "week_start": t.week_start,
            "post_count": t.post_count,
            "total_views": t.total_views,
            "avg_views": t.avg_views,
            "growth_rate": t.growth_rate,
        }
        for t in trends
    ]


# Serve built React frontend (for Docker / Render / HF Spaces)
frontend_dist = Path(__file__).resolve().parents[3] / "frontend_dist"
if frontend_dist.exists():
    assets_dir = frontend_dist / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        dist_root = frontend_dist.resolve()
        if full_path:
            candidate = (dist_root / full_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(str(candidate))
        return FileResponse(str(dist_root / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
