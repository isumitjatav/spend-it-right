"""Workflow orchestrating the three agents and planner.

Uses LangGraph when available, with a deterministic sequential state-machine
fallback so the backend runs cleanly on environments without LangGraph.
"""
import json
import time
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import InMemorySaver
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False

from sqlalchemy.orm import Session

from src.data.schema import CampaignBrief, SpendingPlan, PlanAllocation, Creator
from src.agents.trend_scout import TrendScout, create_trend_scout_agent
from src.agents.influencer_intel import InfluencerIntel, create_influencer_intel_agent
from src.agents.campaign_auditor import CampaignAuditor, create_campaign_auditor_agent
from src.agents.planner import Planner, create_planner_agent, PlanOutput

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    """State passed through the workflow."""
    brief_id: int
    plan_date: datetime
    budget: Optional[int] = None
    brief: Optional[CampaignBrief] = None
    trend_forecasts: Optional[List] = None
    eligible_creators: Optional[List] = None
    final_plan: Optional[PlanOutput] = None
    plan_id: Optional[int] = None
    latency_ms: float = 0.0
    error: Optional[str] = None


def load_brief(state: AgentState, session: Session) -> AgentState:
    """Load campaign brief from database."""
    brief = session.query(CampaignBrief).filter(CampaignBrief.id == state.brief_id).first()
    if not brief:
        state.error = f"Brief {state.brief_id} not found"
        return state
    state.brief = brief
    return state


def run_trend_scout(state: AgentState, session: Session) -> AgentState:
    """Run Trend Scout agent."""
    if state.error:
        return state
    try:
        scout = create_trend_scout_agent(session)
        state.trend_forecasts = scout.run(state.plan_date, top_k=50)
        logger.info(f"Trend Scout: {len(state.trend_forecasts)} forecasts")
    except Exception as e:
        state.error = f"Trend Scout failed: {e}"
        logger.exception("Trend Scout error")
    return state


def get_eligible_creators(state: AgentState, session: Session) -> AgentState:
    """Get eligible creators for the brief."""
    if state.error:
        return state
    try:
        planner = create_planner_agent(session, None, None, None)
        state.eligible_creators = planner.get_eligible_creators(state.brief, state.plan_date)
        logger.info(f"Eligible creators: {len(state.eligible_creators)}")
    except Exception as e:
        state.error = f"Eligibility check failed: {e}"
        logger.exception("Eligibility error")
    return state


def run_planner(state: AgentState, session: Session) -> AgentState:
    """Run Planner to combine all agents and produce final plan."""
    if state.error:
        return state
    try:
        scout = create_trend_scout_agent(session)
        intel = create_influencer_intel_agent(session)
        auditor = create_campaign_auditor_agent(session)
        planner = create_planner_agent(session, scout, intel, auditor)

        state.final_plan = planner.generate_plan(state.brief, state.plan_date, state.budget)
        logger.info(f"Plan generated: {len(state.final_plan.allocations)} allocations, {state.final_plan.total_allocated:,} spent")
    except Exception as e:
        state.error = f"Planner failed: {e}"
        logger.exception("Planner error")
    return state


def save_plan(state: AgentState, session: Session) -> AgentState:
    """Save spending plan to database."""
    if state.error or not state.final_plan:
        return state
    try:
        agent_outputs_dict = {
            "trend_scout": state.final_plan.agent_contributions.get("trend_scout"),
            "influencer_intel": state.final_plan.agent_contributions.get("influencer_intel"),
            "campaign_auditor": state.final_plan.agent_contributions.get("campaign_auditor"),
        }
        plan = SpendingPlan(
            brief_id=state.brief_id,
            plan_date=state.plan_date,
            total_budget=state.final_plan.budget,
            allocated_budget=state.final_plan.total_allocated,
            status="draft",
            reasoning=state.final_plan.reasoning,
            agent_outputs=json.dumps(agent_outputs_dict, default=float),
            rejected_creators=json.dumps(state.final_plan.rejected_creators),
            what_would_change=json.dumps(state.final_plan.what_would_change),
            llm_cost_usd=state.final_plan.llm_cost_usd,
            llm_model=state.final_plan.llm_model,
            latency_ms=state.latency_ms,
        )
        session.add(plan)
        session.flush()

        for alloc in state.final_plan.allocations:
            db_alloc = PlanAllocation(
                plan_id=plan.id,
                creator_id=alloc.creator_id,
                num_posts=alloc.num_posts,
                amount=alloc.amount,
                expected_low=alloc.expected_low,
                expected_high=alloc.expected_high,
                expected_median=alloc.expected_median,
                rank=alloc.rank,
                rejection_reason=alloc.reasoning
            )
            session.add(db_alloc)

        session.commit()
        state.plan_id = plan.id
        logger.info(f"Plan saved with ID {plan.id}")
    except Exception as e:
        session.rollback()
        state.error = f"Save failed: {e}"
        logger.exception("Save error")
    return state


def create_workflow(session: Session):
    """Create the LangGraph workflow (if installed)."""
    if not HAS_LANGGRAPH:
        return None

    def load_brief_node(state): return load_brief(state, session)
    def trend_scout_node(state): return run_trend_scout(state, session)
    def eligible_node(state): return get_eligible_creators(state, session)
    def planner_node(state): return run_planner(state, session)
    def save_node(state): return save_plan(state, session)

    graph = StateGraph(AgentState)

    graph.add_node("load_brief", load_brief_node)
    graph.add_node("trend_scout", trend_scout_node)
    graph.add_node("get_eligible", eligible_node)
    graph.add_node("planner", planner_node)
    graph.add_node("save_plan", save_node)

    graph.add_edge(START, "load_brief")
    graph.add_edge("load_brief", "trend_scout")
    graph.add_edge("trend_scout", "get_eligible")
    graph.add_edge("get_eligible", "planner")
    graph.add_edge("planner", "save_plan")
    graph.add_edge("save_plan", END)

    return graph.compile(checkpointer=InMemorySaver())


def run_plan_generation(
    brief_id: int,
    plan_date: datetime,
    budget: Optional[int] = None,
    session: Session = None
) -> Dict[str, Any]:
    """Run the complete plan generation workflow."""
    if session is None:
        import os
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        db_path = os.environ.get("SPEND_IT_RIGHT_DB", "data/spend_it_right_youniverse.db")
        engine = create_engine(f"sqlite:///{db_path}")
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()

    t0 = time.perf_counter()
    initial_state = AgentState(
        brief_id=brief_id,
        plan_date=plan_date,
        budget=budget
    )

    workflow = create_workflow(session)
    if workflow is not None:
        config = {"configurable": {"thread_id": f"plan_{brief_id}_{plan_date.isoformat()}"}}
        result_state = workflow.invoke(initial_state, config)
        final_state = AgentState(**result_state) if isinstance(result_state, dict) else result_state
    else:
        final_state = load_brief(initial_state, session)
        final_state = run_trend_scout(final_state, session)
        final_state = get_eligible_creators(final_state, session)
        final_state = run_planner(final_state, session)
        final_state.latency_ms = (time.perf_counter() - t0) * 1000.0
        final_state = save_plan(final_state, session)

    if final_state.error:
        return {"success": False, "error": final_state.error}

    plan = final_state.final_plan
    allocations_out = []
    for a in plan.allocations:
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
        "success": True,
        "plan": {
            "id": final_state.plan_id,
            "brief_id": brief_id,
            "plan_date": plan_date.isoformat(),
            "status": "draft",
            "allocations": allocations_out,
            "total_allocated": plan.total_allocated,
            "allocated_budget": plan.total_allocated,
            "total_budget": plan.budget,
            "budget": plan.budget,
            "rejected_creators": plan.rejected_creators,
            "reasoning": plan.reasoning,
            "agent_contributions": plan.agent_contributions,
            "what_would_change": plan.what_would_change,
            "llm_cost_usd": plan.llm_cost_usd,
            "llm_model": plan.llm_model,
            "latency_ms": round(final_state.latency_ms, 1),
        }
    }