"""Planner Agent: Combines three agents' outputs, allocates budget, settles disagreements.

Uses LLM for reasoning, explanation, and handling follow-up questions.
Every number must come from trained models/data, not LLM hallucination.
"""
import logging
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum

import numpy as np
from sqlalchemy import func, and_
from sqlalchemy.orm import Session

from src.data.schema import (
    Creator, Post, CampaignBrief, SpendingPlan, PlanAllocation, ModelMetrics
)
from src.agents.trend_scout import TrendScout, TopicForecast
from src.agents.influencer_intel import InfluencerIntel, PredictionResult
from src.agents.campaign_auditor import CampaignAuditor, AnomalyFlag

logger = logging.getLogger(__name__)


# Rate card from problem statement
RATE_CARD = [
    (0, 9999, 5000),
    (10000, 49999, 12000),
    (50000, 249999, 40000),
    (250000, 999999, 120000),
    (1000000, float('inf'), 300000),
]


def get_price_per_post(followers: int) -> int:
    for low, high, price in RATE_CARD:
        if low <= followers <= high:
            return price
    return RATE_CARD[-1][2]


class AgentSignal(Enum):
    """Signal from each agent about a creator."""
    STRONG_BUY = "strong_buy"
    BUY = "buy"
    NEUTRAL = "neutral"
    AVOID = "avoid"
    STRONG_AVOID = "strong_avoid"


@dataclass
class CreatorAssessment:
    """Combined assessment of a creator from all three agents."""
    creator_id: int
    username: str
    follower_count: int
    price_band: int
    price_per_post: int
    category: str

    # Trend Scout signal
    trend_score: float  # 0-1, topic growth alignment
    trend_topics: List[str]

    # Influencer Intel prediction
    predicted_views: float
    predicted_low: float
    predicted_high: float
    usual_views: float
    intel_confidence: float

    # Campaign Auditor signal
    anomaly_score: float
    anomaly_type: Optional[str]
    auditor_flagged: bool

    # Combined
    composite_score: float
    signal: AgentSignal
    max_posts_allowed: int = 3
    max_budget_share: float = 0.35


@dataclass
class AllocationDecision:
    """Final allocation for a creator."""
    creator_id: int
    num_posts: int
    amount: int
    expected_low: int
    expected_high: int
    expected_median: int
    rank: int
    reasoning: str


@dataclass
class PlanOutput:
    """Complete spending plan output."""
    allocations: List[AllocationDecision]
    total_allocated: int
    budget: int
    rejected_creators: List[Dict[str, Any]]
    reasoning: str
    agent_contributions: Dict[str, Any]
    what_would_change: List[str]
    llm_cost_usd: float = 0.0
    llm_model: str = "template-fallback"


class Planner:
    """Planner Agent: Orchestrates three agents and produces spending plan."""

    def __init__(
        self,
        session: Session,
        trend_scout: TrendScout,
        influencer_intel: InfluencerIntel,
        campaign_auditor: CampaignAuditor,
        llm_client=None,  # Will be injected for LLM reasoning
    ):
        self.session = session
        self.trend_scout = trend_scout
        self.influencer_intel = influencer_intel
        self.campaign_auditor = campaign_auditor
        self.llm_client = llm_client

    def get_eligible_creators(self, brief: CampaignBrief, as_of_date: datetime) -> List[Creator]:
        """Get creators matching brief with 3+ posts in previous 28 days."""
        brief_topics = json.loads(brief.topics) if brief.topics else []
        avoid_topics = json.loads(brief.avoid_topics) if brief.avoid_topics else []

        cutoff = as_of_date - timedelta(days=28)

        # Base query: creators with 3+ recent posts
        creators = self.session.query(Creator).join(Post).filter(
            Post.posted_at >= cutoff,
            Post.posted_at < as_of_date,
        ).group_by(Creator.id).having(
            func.count(Post.id) >= 3
        ).all()

        brief_set = {t.lower() for t in brief_topics}
        avoid_set = {a.lower() for a in avoid_topics}

        # Match brief by category OR recent post hashtags, and exclude avoid topics
        filtered = []
        for c in creators:
            recent_posts = self.session.query(Post).filter(
                Post.creator_id == c.id,
                Post.posted_at >= cutoff,
                Post.posted_at < as_of_date
            ).all()

            has_avoid = False
            matches_brief = (not brief_set) or ((c.category or "").lower() in brief_set)
            for p in recent_posts:
                try:
                    tags = [t.lower() for t in (json.loads(p.hashtags) if p.hashtags else [])]
                except Exception:
                    tags = []
                if any(t in avoid_set for t in tags):
                    has_avoid = True
                    break
                if not matches_brief and any(t in brief_set for t in tags):
                    matches_brief = True

            if not has_avoid and matches_brief:
                filtered.append(c)

        return filtered

    def assess_creators(
        self,
        creators: List[Creator],
        brief: CampaignBrief,
        as_of_date: datetime,
        trend_forecasts: List[TopicForecast]
    ) -> List[CreatorAssessment]:
        """Run all three agents on eligible creators."""
        brief_topics = json.loads(brief.topics) if brief.topics else []
        trend_topics_set = set(f.topic for f in trend_forecasts[:20])  # Top 20 trending

        creator_ids = [c.id for c in creators]

        # Run Influencer Intel predictions
        intel_preds = self.influencer_intel.predict_batch(creator_ids, as_of_date, brief_topics)
        intel_map = {p.creator_id: p for p in intel_preds}

        # Run Campaign Auditor
        auditor_results = self.campaign_auditor.run(creator_ids, as_of_date, top_k=len(creator_ids))
        auditor_map = {r.creator_id: r for r in auditor_results}

        assessments = []
        for creator in creators:
            intel = intel_map.get(creator.id)
            audit = auditor_map.get(creator.id)

            # Trend score: how many of creator's recent topics are trending
            recent_posts = self.session.query(Post).filter(
                Post.creator_id == creator.id,
                Post.posted_at >= as_of_date - timedelta(days=28),
                Post.posted_at < as_of_date
            ).all()

            creator_topics = set()
            for p in recent_posts:
                try:
                    tags = json.loads(p.hashtags) if p.hashtags else []
                    creator_topics.update(t.lower() for t in tags)
                except:
                    pass

            trend_overlap = len(creator_topics & trend_topics_set)
            trend_score = min(1.0, trend_overlap / max(1, len(trend_topics_set)) * 3)  # Boost

            # Influencer Intel data
            pred_views = intel.predicted_views if intel else creator.follower_count * 0.1
            pred_low = intel.lower_80 if intel else pred_views * 0.5
            pred_high = intel.upper_80 if intel else pred_views * 1.5
            usual = intel.usual_views if intel else creator.follower_count * 0.1
            intel_conf = intel.coverage_estimate if intel else 0.5

            # Campaign Auditor data
            anomaly_score = audit.anomaly_score if audit else 0.0
            anomaly_type = audit.anomaly_type if audit else None
            flagged = audit.flagged if audit else False

            # Campaign Auditor penalty: only penalize high-confidence anomalies (> 0.75)
            # so organic YouTube hiatuses are not falsely pruned
            effective_anomaly = anomaly_score if anomaly_score > 0.75 else 0.0
            performance_score = min(1.0, pred_views / max(1, usual) / 3) if usual > 0 else 0
            composite = (
                0.4 * performance_score +
                0.3 * trend_score +
                0.3 * (1 - effective_anomaly)
            )

            # Determine signal
            if anomaly_score > 0.85:
                signal = AgentSignal.STRONG_AVOID
            elif anomaly_score > 0.75:
                signal = AgentSignal.AVOID
            elif composite > 0.7:
                signal = AgentSignal.STRONG_BUY
            elif composite > 0.5:
                signal = AgentSignal.BUY
            elif composite > 0.3:
                signal = AgentSignal.NEUTRAL
            else:
                signal = AgentSignal.AVOID

            assessment = CreatorAssessment(
                creator_id=creator.id,
                username=creator.username,
                follower_count=creator.follower_count,
                price_band=creator.price_band,
                price_per_post=get_price_per_post(creator.follower_count),
                category=creator.category,
                trend_score=trend_score,
                trend_topics=list(creator_topics & trend_topics_set),
                predicted_views=pred_views,
                predicted_low=pred_low,
                predicted_high=pred_high,
                usual_views=usual,
                intel_confidence=intel_conf,
                anomaly_score=anomaly_score,
                anomaly_type=anomaly_type,
                auditor_flagged=flagged,
                composite_score=composite,
                signal=signal,
            )
            assessments.append(assessment)

        # Sort by composite score descending
        assessments.sort(key=lambda x: x.composite_score, reverse=True)
        return assessments

    def allocate_budget(
        self,
        assessments: List[CreatorAssessment],
        budget: int,
        brief: CampaignBrief
    ) -> Tuple[List[AllocationDecision], List[Dict[str, Any]]]:
        """Allocate budget across creators following all constraints.

        Constraints:
        - Back at least 4 creators
        - Max 2 creators with 1M+ followers
        - Max 3 posts per creator
        - Max 35% of budget on any creator
        """
        allocations = []
        rejected = []
        remaining_budget = budget
        mega_count = 0  # Creators with 1M+ followers
        used_creators = 0

        for i, assess in enumerate(assessments):
            # Check constraints
            is_mega = assess.follower_count >= 1_000_000
            if is_mega and mega_count >= 2:
                rejected.append({
                    "creator_id": assess.creator_id,
                    "username": assess.username,
                    "reason": "Max 2 mega-influencers (1M+ followers) allowed"
                })
                continue

            if assess.signal in (AgentSignal.AVOID, AgentSignal.STRONG_AVOID):
                rejected.append({
                    "creator_id": assess.creator_id,
                    "username": assess.username,
                    "reason": f"Agent signal: {assess.signal.value} (anomaly: {assess.anomaly_type})"
                })
                continue

            # Max posts we can buy
            max_posts = min(3, assess.max_posts_allowed)
            price_per_post = assess.price_per_post

            # Max budget for this creator (35% of total budget)
            max_creator_budget = int(budget * 0.35)

            # Determine optimal posts: start with 1, add more if budget allows and score high
            posts_to_buy = 1
            if assess.composite_score > 0.7 and remaining_budget >= price_per_post * 2:
                posts_to_buy = 2
            if assess.composite_score > 0.8 and remaining_budget >= price_per_post * 3:
                posts_to_buy = 3

            # Cap by budget
            while posts_to_buy > 0 and price_per_post * posts_to_buy > min(remaining_budget, max_creator_budget):
                posts_to_buy -= 1

            if posts_to_buy == 0:
                rejected.append({
                    "creator_id": assess.creator_id,
                    "username": assess.username,
                    "reason": "Insufficient budget for even 1 post"
                })
                continue

            amount = price_per_post * posts_to_buy
            expected_median = int(assess.predicted_views * posts_to_buy)
            expected_low = int(assess.predicted_low * posts_to_buy)
            expected_high = int(assess.predicted_high * posts_to_buy)

            allocation = AllocationDecision(
                creator_id=assess.creator_id,
                num_posts=posts_to_buy,
                amount=amount,
                expected_low=expected_low,
                expected_high=expected_high,
                expected_median=expected_median,
                rank=used_creators + 1,
                reasoning=self._generate_allocation_reasoning(assess, posts_to_buy)
            )

            allocations.append(allocation)
            remaining_budget -= amount
            used_creators += 1
            if is_mega:
                mega_count += 1

            # Stop if we have enough creators and budget is tight
            if used_creators >= 10 and remaining_budget < budget * 0.1:
                break

        # Ensure minimum 4 creators
        if used_creators < 4:
            # Relax constraints and add more
            for assess in assessments:
                if used_creators >= 4:
                    break
                if any(a.creator_id == assess.creator_id for a in allocations):
                    continue
                # Force add with 1 post
                price = assess.price_per_post
                if remaining_budget >= price:
                    allocation = AllocationDecision(
                        creator_id=assess.creator_id,
                        num_posts=1,
                        amount=price,
                        expected_low=int(assess.predicted_low),
                        expected_high=int(assess.predicted_high),
                        expected_median=int(assess.predicted_views),
                        rank=used_creators + 1,
                        reasoning=f"Added to meet minimum 4 creators requirement"
                    )
                    allocations.append(allocation)
                    remaining_budget -= price
                    used_creators += 1

        # Re-sort by expected median descending for final ranking
        allocations.sort(key=lambda x: x.expected_median, reverse=True)
        for i, a in enumerate(allocations):
            a.rank = i + 1

        return allocations, rejected

    def _generate_allocation_reasoning(self, assess: CreatorAssessment, posts: int) -> str:
        """Generate human-readable reasoning for allocation."""
        reasons = []
        if assess.trend_score > 0.5:
            reasons.append(f"Strong trend alignment ({assess.trend_score:.0%}) on topics: {', '.join(assess.trend_topics[:3])}")
        if assess.predicted_views > assess.usual_views * 1.5:
            reasons.append(f"Influencer Intel predicts {assess.predicted_views:,.0f} views ({assess.predicted_views/assess.usual_views:.1f}x usual)")
        elif assess.predicted_views > assess.usual_views:
            reasons.append(f"Influencer Intel predicts above-average performance")
        if assess.anomaly_score < 0.2:
            reasons.append("Campaign Auditor: clean history")
        elif assess.anomaly_score < 0.5:
            reasons.append(f"Campaign Auditor: minor concerns ({assess.anomaly_type})")
        return "; ".join(reasons) if reasons else "Meets basic criteria"

    def generate_plan(
        self,
        brief: CampaignBrief,
        as_of_date: datetime,
        budget: Optional[int] = None
    ) -> PlanOutput:
        """Main entry point: generate complete spending plan."""
        budget = budget or brief.budget
        logger.info(f"Generating plan for brief '{brief.name}' at {as_of_date.date()}, budget={budget}")

        # Step 1: Run Trend Scout
        trend_forecasts = self.trend_scout.run(as_of_date, top_k=50)

        # Step 2: Get eligible creators
        eligible = self.get_eligible_creators(brief, as_of_date)
        logger.info(f"Found {len(eligible)} eligible creators")

        # Step 3: Assess all creators with three agents
        assessments = self.assess_creators(eligible, brief, as_of_date, trend_forecasts)

        # Step 4: Allocate budget
        allocations, rejected = self.allocate_budget(assessments, budget, brief)

        # Step 5: Generate LLM reasoning (with cost/latency tracking & deterministic fallback)
        reasoning, llm_cost_usd, llm_model = self._generate_llm_reasoning(
            brief, as_of_date, allocations, rejected, assessments, trend_forecasts
        )

        # Step 6: What would change the plan
        what_would_change = self._generate_sensitivity_analysis(assessments, allocations, budget)

        total_allocated = sum(a.amount for a in allocations)

        return PlanOutput(
            allocations=allocations,
            total_allocated=total_allocated,
            budget=budget,
            rejected_creators=rejected[:10],  # Top 10 rejected
            reasoning=reasoning,
            agent_contributions={
                "trend_scout": {
                    "top_topics": [{"topic": f.topic, "growth": f.growth_rate} for f in trend_forecasts[:10]],
                    "method": "Momentum + EWMA + damped trend time-series forecasting"
                },
                "influencer_intel": {
                    "model": "HistGradientBoosting/LightGBM quantile regression + CQR",
                    "predictions_count": len([a for a in assessments if a.intel_confidence > 0]),
                    "avg_interval_width": float(np.mean([a.predicted_high - a.predicted_low for a in assessments if a.intel_confidence > 0])) if any(a.intel_confidence > 0 for a in assessments) else 0.0
                },
                "campaign_auditor": {
                    "flagged_count": len([a for a in assessments if a.auditor_flagged]),
                    "anomaly_types": list(set(a.anomaly_type for a in assessments if a.anomaly_type))
                }
            },
            what_would_change=what_would_change,
            llm_cost_usd=llm_cost_usd,
            llm_model=llm_model,
        )

    def _generate_llm_reasoning(
        self,
        brief: CampaignBrief,
        as_of_date: datetime,
        allocations: List[AllocationDecision],
        rejected: List[Dict],
        assessments: List[CreatorAssessment],
        trend_forecasts: List[TopicForecast]
    ) -> Tuple[str, float, str]:
        """Generate grounded reasoning using LLMClient (never invents numbers) or deterministic template."""
        from src.llm import LLMClient
        client = self.llm_client if isinstance(self.llm_client, LLMClient) else LLMClient()

        lines = [
            f"Spending Plan for '{brief.name}' (Budget: {brief.budget:,})",
            f"Generated on {as_of_date.strftime('%Y-%m-%d')}",
            "",
            f"ALLOCATIONS ({len(allocations)} creators, {sum(a.amount for a in allocations):,} allocated):",
        ]
        for a in allocations:
            creator = self.session.query(Creator).filter(Creator.id == a.creator_id).first()
            uname = creator.username if creator else f"creator_{a.creator_id}"
            cat = creator.category if creator else "unknown"
            lines.append(
                f"  {a.rank}. @{uname} ({cat}) - "
                f"{a.num_posts} post(s), ₹{a.amount:,} - "
                f"Expected: {a.expected_low:,}–{a.expected_high:,} views (median {a.expected_median:,})"
            )

        lines.extend(["", f"REJECTED (top {min(5, len(rejected))}):"])
        for r in rejected[:5]:
            lines.append(f"  - @{r['username']}: {r['reason']}")

        lines.extend([
            "",
            "AGENT AGREEMENT ANALYSIS:",
            f"  Trend Scout identified {len(trend_forecasts)} growing topics; "
            f"top: {', '.join([f.topic for f in trend_forecasts[:3]])}",
            f"  Influencer Intel provided predictions for {len([a for a in assessments if a.intel_confidence > 0])} creators "
            f"with conformal 80% intervals",
            f"  Campaign Auditor flagged {len([a for a in assessments if a.auditor_flagged])} creators "
            f"for anomalies: {', '.join(sorted(set(a.anomaly_type for a in assessments if a.anomaly_type))) or 'none'}",
            "",
            "KEY DISAGREEMENTS SETTLED:",
        ])
        for a in assessments[:10]:
            trend_positive = a.trend_score > 0.5
            intel_positive = a.predicted_views > a.usual_views
            auditor_clean = not a.auditor_flagged
            if trend_positive and not intel_positive:
                lines.append(f"  - @{a.username}: Trend Scout favors (trending topic) but Influencer Intel predicts below-usual performance. Sided with Influencer Intel (trained model > topic trend).")
            elif not trend_positive and intel_positive:
                lines.append(f"  - @{a.username}: Influencer Intel predicts strong performance outside top trends. Sided with Influencer Intel (creator-specific model > general trend).")
            elif not auditor_clean and intel_positive:
                lines.append(f"  - @{a.username}: Campaign Auditor flagged ({a.anomaly_type}) while Influencer Intel predicts strong views. Down-weighted/avoided as risk precaution.")

        base_summary = "\n".join(lines)
        llm_res = client.complete(
            system_prompt=(
                "You are a concise, honest marketing analytics advisor summarizing a spending plan. "
                "STRICT RULE: Only cite numbers present verbatim in the supplied plan summary. Never invent numbers."
            ),
            user_prompt=(
                "Write a crisp 2-paragraph executive rationale explaining (1) why the top creators were backed "
                "and how uncertainty/risk shaped choices, and (2) how agent disagreements were settled.\n\n"
                + base_summary
            ),
            max_tokens=350,
        )
        if not llm_res["used_fallback"] and llm_res["text"]:
            return llm_res["text"] + "\n\n---\n" + base_summary, llm_res["cost_usd"], llm_res["model"]
        return base_summary, llm_res["cost_usd"], llm_res["model"]

    def _generate_sensitivity_analysis(
        self,
        assessments: List[CreatorAssessment],
        allocations: List[AllocationDecision],
        budget: int
    ) -> List[str]:
        """Identify what new information would change the plan."""
        changes = []

        # Budget sensitivity
        allocated = sum(a.amount for a in allocations)
        if allocated < budget * 0.9:
            changes.append(f"Budget increase: {budget - allocated:,} unallocated; could add more creators or posts")

        # Near-miss creators
        allocated_ids = {a.creator_id for a in allocations}
        for a in assessments:
            if a.creator_id in allocated_ids:
                continue
            if a.signal == AgentSignal.BUY:
                changes.append(f"Adding @{a.username} (score {a.composite_score:.2f}) would improve plan if budget increased by {a.price_per_post:,}")
                break

        # Risk sensitivity
        risky = [a for a in assessments if a.creator_id in allocated_ids and a.anomaly_score > 0.3]
        if risky:
            changes.append(f"{len(risky)} allocated creators have anomaly scores > 0.3; new audit data could change their allocation")

        # Trend sensitivity
        if len([a for a in assessments if a.trend_score > 0.5]) < 3:
            changes.append("Few creators align with trending topics; new trend data could shift allocations significantly")

        return changes[:5]  # Top 5

    def answer_followup(
        self,
        brief: CampaignBrief,
        plan: PlanOutput,
        question: str,
        as_of_date: datetime
    ) -> str:
        """Answer follow-up questions from brand manager (with grounded LLM or deterministic fallback)."""
        import re
        from src.llm import LLMClient

        q = question.lower()
        if "budget" in q and ("cut" in q or "reduce" in q or "lower" in q or "change" in q or "set" in q):
            nums = re.findall(r'[\d,]+', q)
            for n in nums:
                new_budget = int(n.replace(',', ''))
                if new_budget >= 50_000:
                    new_plan = self.generate_plan(brief, as_of_date, new_budget)
                    top_name = "N/A"
                    if new_plan.allocations:
                        tc = self.session.query(Creator).filter(Creator.id == new_plan.allocations[0].creator_id).first()
                        top_name = f"@{tc.username}" if tc else str(new_plan.allocations[0].creator_id)
                    return (
                        f"Updated plan for budget ₹{new_budget:,}: allocates ₹{new_plan.total_allocated:,} "
                        f"across {len(new_plan.allocations)} creators. Top pick: {top_name}."
                    )

        client = self.llm_client if isinstance(self.llm_client, LLMClient) else LLMClient()
        ctx = (
            f"Brief: {brief.name} | Budget: ₹{plan.budget:,} | Allocated: ₹{plan.total_allocated:,}\n"
            f"Reasoning:\n{plan.reasoning}\n"
            f"Rejected: {json.dumps(plan.rejected_creators[:10])}\n"
            f"What would change: {json.dumps(getattr(plan, 'what_would_change', []))}"
        )
        llm_res = client.complete(
            system_prompt=(
                "Answer the brand manager's question concisely using ONLY numbers and facts in the provided plan context. "
                "Never invent metrics."
            ),
            user_prompt=f"Context:\n{ctx}\n\nQuestion: {question}",
            max_tokens=250,
        )
        if not llm_res["used_fallback"] and llm_res["text"]:
            return llm_res["text"]

        if "why not" in q or "why rejected" in q:
            # Find mentioned creator
            for r in plan.rejected_creators:
                uname = r.get("username", "") if isinstance(r, dict) else ""
                if uname and uname.lower() in q:
                    return f"@{uname} was rejected because: {r.get('reason', 'Did not meet ranking criteria')}"

        if "change" in q:
            items = getattr(plan, "what_would_change", []) or []
            if items:
                return "What would change this plan:\n- " + "\n- ".join(items)

        if "why" in q and ("choose" in q or "select" in q or "pick" in q):
            if plan.allocations:
                top = plan.allocations[0]
                cid = top["creator_id"] if isinstance(top, dict) else top.creator_id
                reasoning = top["reasoning"] if isinstance(top, dict) else top.reasoning
                creator = self.session.query(Creator).filter(Creator.id == cid).first()
                return f"Top pick @{creator.username if creator else cid}: {reasoning}"

        return "I can answer questions about budget changes, creator selections, rejections, and risk factors. Try asking: 'Why not @username?', 'Cut budget to 600000', or 'What would change the plan?'"


def create_planner_agent(
    session: Session,
    trend_scout: TrendScout,
    influencer_intel: InfluencerIntel,
    campaign_auditor: CampaignAuditor,
    llm_client=None
) -> Planner:
    """Factory function for LangGraph integration."""
    return Planner(session, trend_scout, influencer_intel, campaign_auditor, llm_client)