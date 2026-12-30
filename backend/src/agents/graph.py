"""Workflow orchestrating the three agents and planner.

Uses LangGraph when available, with a deterministic sequential state-machine
fallback so the backend runs cleanly on lightweight environments.
"""
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import InMemorySaver
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False

from sqlalchemy.orm import Session

from src.agents.campaign_auditor import create_campaign_auditor_agent
from src.agents.influencer_intel import create_influencer_intel_agent
from src.agents.planner import PlanOutput, create_planner_agent
from src.agents.trend_scout import create_trend_scout_agent
from src.data.schema import CampaignBrief, Creator, PlanAllocation, SpendingPlan

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    brief_id: int
    plan_date: datetime
    budget: Optional[int] = None
    constraints: Optional[Dict[str, Any]] = None
    brief: Optional[CampaignBrief] = None
    trend_forecasts: Optional[List] = None
    eligible_creators: Optional[List] = None
    final_plan: Optional[PlanOutput] = None
    plan_id: Optional[int] = None
    latency_ms: float = 0.0
    error: Optional[str] = None


def persist_plan_output(
    session: Session,
    brief_id: int,
    plan_date: datetime,
    plan_output: PlanOutput,
    latency_ms: float = 0.0,
) -> SpendingPlan:
    """Persist a PlanOutput to SQLite and return the saved SpendingPlan row."""
    agent_outputs_dict = dict(plan_output.agent_contributions or {})
    agent_outputs_dict["disagreements"] = plan_output.disagreements or []
    agent_outputs_dict["constraints"] = plan_output.constraints or {}

    plan = SpendingPlan(
        brief_id=brief_id,
        plan_date=plan_date,
        total_budget=plan_output.budget,
        allocated_budget=plan_output.total_allocated,
        status="draft",
        reasoning=plan_output.reasoning,
        agent_outputs=json.dumps(agent_outputs_dict, default=float),
        rejected_creators=json.dumps(plan_output.rejected_creators),
        what_would_change=json.dumps(plan_output.what_would_change),
        llm_cost_usd=plan_output.llm_cost_usd,
        llm_model=plan_output.llm_model,
        latency_ms=latency_ms,
    )
    session.add(plan)
    session.flush()

    for alloc in plan_output.allocations:
        session.add(PlanAllocation(
            plan_id=plan.id,
            creator_id=alloc.creator_id,
            num_posts=alloc.num_posts,
            amount=alloc.amount,
            expected_low=alloc.expected_low,
            expected_high=alloc.expected_high,
            expected_median=alloc.expected_median,
            rank=alloc.rank,
            rejection_reason=alloc.reasoning,
        ))
    session.commit()
    return plan


def serialize_plan_output(
    session: Session,
    plan_id: int,
    brief_id: int,
    plan_date: datetime,
    plan_output: PlanOutput,
    status: str = "draft",
    latency_ms: float = 0.0,
) -> Dict[str, Any]:
    allocations_out = []
    for a in plan_output.allocations:
        c = session.query(Creator).filter(Creator.id == a.creator_id).first()
        allocations_out.append({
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
            "reasoning": a.reasoning,
        })
    return {
        "id": plan_id,
        "brief_id": brief_id,
        "plan_date": plan_date.isoformat(),
        "status": status,
        "allocations": allocations_out,
        "total_allocated": plan_output.total_allocated,
        "allocated_budget": plan_output.total_allocated,
        "total_budget": plan_output.budget,
        "budget": plan_output.budget,
        "rejected_creators": plan_output.rejected_creators,
        "reasoning": plan_output.reasoning,
        "agent_contributions": plan_output.agent_contributions,
        "agent_outputs": plan_output.agent_contributions,
        "disagreements": plan_output.disagreements or [],
        "constraints": plan_output.constraints or {},
        "what_would_change": plan_output.what_would_change,
        "llm_cost_usd": plan_output.llm_cost_usd,
        "llm_model": plan_output.llm_model,
        "latency_ms": round(latency_ms, 1),
    }


def load_brief(state: AgentState, session: Session) -> AgentState:
    brief = session.query(CampaignBrief).filter(CampaignBrief.id == state.brief_id).first()
    if not brief:
        state.error = f"Brief {state.brief_id} not found"
        return state
    state.brief = brief
    return state


def run_planner(state: AgentState, session: Session) -> AgentState:
    if state.error:
        return state
    try:
        scout = create_trend_scout_agent(session)
        intel = create_influencer_intel_agent(session)
        auditor = create_campaign_auditor_agent(session)
        planner = create_planner_agent(session, scout, intel, auditor)
        state.final_plan = planner.generate_plan(
            state.brief, state.plan_date, budget=state.budget, constraints=state.constraints
        )
    except Exception as e:
        state.error = f"Planner failed: {e}"
        logger.exception("Planner error")
    return state


def save_plan(state: AgentState, session: Session) -> AgentState:
    if state.error or not state.final_plan:
        return state
    try:
        db_plan = persist_plan_output(session, state.brief_id, state.plan_date, state.final_plan, state.latency_ms)
        state.plan_id = db_plan.id
    except Exception as e:
        session.rollback()
        state.error = f"Save failed: {e}"
        logger.exception("Save error")
    return state


def run_plan_generation(
    brief_id: int,
    plan_date: datetime,
    budget: Optional[int] = None,
    constraints: Optional[Dict[str, Any]] = None,
    session: Session = None,
) -> Dict[str, Any]:
    if session is None:
        import os
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        db_path = os.environ.get("SPEND_IT_RIGHT_DB", "data/spend_it_right_youniverse.db")
        engine = create_engine(f"sqlite:///{db_path}")
        session = sessionmaker(bind=engine)()

    t0 = time.perf_counter()
    state = AgentState(brief_id=brief_id, plan_date=plan_date, budget=budget, constraints=constraints)
    state = load_brief(state, session)
    state = run_planner(state, session)
    state.latency_ms = (time.perf_counter() - t0) * 1000.0
    state = save_plan(state, session)

    if state.error:
        return {"success": False, "error": state.error}

    return {
        "success": True,
        "plan": serialize_plan_output(
            session, state.plan_id, brief_id, plan_date, state.final_plan, status="draft", latency_ms=state.latency_ms
        ),
    }
