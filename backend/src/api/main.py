"""FastAPI backend for Spend It Right."""
import json
import os
import logging
from datetime import datetime
from typing import List, Optional
from contextlib import asynccontextmanager

from pathlib import Path
from fastapi import FastAPI, HTTPException, Depends, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.data.schema import (
    Base, Creator, Post, CampaignBrief, SpendingPlan, PlanAllocation, TopicTrend, ModelMetrics
)
from src.agents.graph import run_plan_generation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.makedirs("data", exist_ok=True)
DB_PATH = os.environ.get("SPEND_IT_RIGHT_DB", "data/spend_it_right_youniverse.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base.metadata.create_all(bind=engine)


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
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def strip_api_prefix(request: Request, call_next):
    """Allow production frontend requests prefixed with /api/* to hit FastAPI routes."""
    if request.url.path.startswith("/api/"):
        request.scope["path"] = request.url.path[4:] or "/"
    return await call_next(request)


class BriefCreate(BaseModel):
    name: str
    brand: str
    goal: str
    audience: str
    topics: List[str]
    avoid_topics: List[str] = []
    budget: int = 1000000


class BriefResponse(BaseModel):
    id: int
    name: str
    brand: str
    goal: str
    audience: str
    topics: List[str]
    avoid_topics: List[str]
    budget: int
    created_at: datetime

    class Config:
        from_attributes = True


class PlanRequest(BaseModel):
    brief_id: int
    plan_date: Optional[datetime] = None
    budget: Optional[int] = None


class AllocationResponse(BaseModel):
    creator_id: int
    username: str
    category: str
    follower_count: int
    num_posts: int
    amount: int
    expected_low: int
    expected_high: int
    expected_median: int
    rank: int
    reasoning: str


class PlanResponse(BaseModel):
    success: bool
    plan: Optional[dict] = None
    error: Optional[str] = None


class StatsResponse(BaseModel):
    creators: int
    posts: int
    topics: int
    unseen_creators: int
    categories: List[str]
    platforms: List[str]


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "spend-it-right"}


@app.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    return {
        "creators": db.query(Creator).count(),
        "posts": db.query(Post).count(),
        "topics": db.query(TopicTrend).count(),
        "unseen_creators": db.query(Creator).filter(Creator.is_unseen == True).count(),
        "categories": [r[0] for r in db.query(Creator.category).distinct().all()],
        "platforms": [r[0] for r in db.query(Creator.platform).distinct().all()],
    }


class FollowupRequest(BaseModel):
    question: str


class ParseBriefRequest(BaseModel):
    text: str


@app.post("/briefs/parse")
def parse_brief_text(body: ParseBriefRequest):
    from src.llm import LLMClient
    client = LLMClient()
    return client.parse_brief(body.text)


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
    plan_date = request.plan_date or datetime.now()
    result = run_plan_generation(
        brief_id=request.brief_id,
        plan_date=plan_date,
        budget=request.budget,
        session=db
    )
    if not result["success"]:
        raise HTTPException(status_code=500, detail=result["error"])
    return PlanResponse(success=True, plan=result["plan"])


@app.get("/plans/{plan_id}")
def get_plan(plan_id: int, db: Session = Depends(get_db)):
    plan = db.query(SpendingPlan).filter(SpendingPlan.id == plan_id).first()
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")
    allocations = db.query(PlanAllocation).filter(PlanAllocation.plan_id == plan_id).order_by(PlanAllocation.rank).all()

    def _load_json(raw, default):
        if not raw:
            return default
        if not isinstance(raw, str):
            return raw
        try:
            return json.loads(raw)
        except Exception:
            return default

    agent_outputs = _load_json(plan.agent_outputs, {})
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
        "status": plan.status,
        "reasoning": plan.reasoning or "",
        "agent_outputs": agent_outputs,
        "agent_contributions": agent_outputs,
        "rejected_creators": rejected_creators,
        "what_would_change": what_would_change,
        "llm_cost_usd": plan.llm_cost_usd or 0.0,
        "llm_model": plan.llm_model or "template-fallback",
        "latency_ms": plan.latency_ms or 0.0,
        "allocations": alloc_out,
    }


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
    question = body.question
    plan = db.query(SpendingPlan).filter(SpendingPlan.id == plan_id).first()
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")
    brief = db.query(CampaignBrief).filter(CampaignBrief.id == plan.brief_id).first()

    from src.agents.planner import create_planner_agent
    from src.agents.trend_scout import create_trend_scout_agent
    from src.agents.influencer_intel import create_influencer_intel_agent
    from src.agents.campaign_auditor import create_campaign_auditor_agent

    scout = create_trend_scout_agent(db)
    intel = create_influencer_intel_agent(db)
    auditor = create_campaign_auditor_agent(db)
    planner = create_planner_agent(db, scout, intel, auditor)

    try:
        agent_outputs = json.loads(plan.agent_outputs) if plan.agent_outputs else {}
    except Exception:
        agent_outputs = {}
    try:
        rejected_creators = json.loads(plan.rejected_creators) if plan.rejected_creators else []
    except Exception:
        rejected_creators = []
    try:
        what_would_change = json.loads(plan.what_would_change) if plan.what_would_change else []
    except Exception:
        what_would_change = []

    plan_output = {
        "allocations": [
            {
                "creator_id": a.creator_id,
                "num_posts": a.num_posts,
                "amount": a.amount,
                "expected_low": a.expected_low,
                "expected_high": a.expected_high,
                "expected_median": a.expected_median,
                "rank": a.rank,
                "reasoning": a.rejection_reason
            }
            for a in db.query(PlanAllocation).filter(PlanAllocation.plan_id == plan_id).all()
        ],
        "total_allocated": plan.allocated_budget,
        "budget": plan.total_budget,
        "rejected_creators": rejected_creators,
        "what_would_change": what_would_change,
        "reasoning": plan.reasoning,
        "agent_contributions": agent_outputs,
    }

    from types import SimpleNamespace
    plan_obj = SimpleNamespace(**plan_output)

    answer = planner.answer_followup(brief, plan_obj, question, plan.plan_date)
    return {"question": question, "answer": answer}


@app.get("/creators")
def list_creators(
    category: Optional[str] = None,
    min_followers: Optional[int] = None,
    max_followers: Optional[int] = None,
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db)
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
def get_trends(
    topic: Optional[str] = None,
    weeks: int = 8,
    db: Session = Depends(get_db)
):
    from datetime import timedelta
    cutoff = datetime.now() - timedelta(weeks=weeks)
    query = db.query(TopicTrend).filter(TopicTrend.week_start >= cutoff)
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


# Serve built React frontend (for Docker / Hugging Face Spaces)
frontend_dist = Path(__file__).resolve().parents[3] / "frontend_dist"
if frontend_dist.exists():
    assets_dir = frontend_dist / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = frontend_dist / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(frontend_dist / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)