"""Planner Agent: Combines three agents' outputs, allocates budget, settles disagreements.

Uses a risk-adjusted constrained portfolio solver honoring all Problem Statement p. 7 rules:
- Back at least 4 creators
- At most 2 creators with 1,000,000+ followers (configurable via live edits)
- At most 3 posts per creator (configurable via live edits)
- Spend at most 35% of the budget on any creator (configurable via live edits)

Every number comes from trained models, the rate card, or historical data.
The LLM layer only reads briefs, summarizes settled disagreements, and handles follow-ups.
"""
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.agents.campaign_auditor import CampaignAuditor
from src.agents.influencer_intel import InfluencerIntel
from src.agents.trend_scout import TopicForecast, TrendScout
from src.data.schema import CampaignBrief, Creator, Post

logger = logging.getLogger(__name__)

# Official rate card from Problem Statement p. 7
RATE_CARD = [
    (0, 9999, 5000),
    (10000, 49999, 12000),
    (50000, 249999, 40000),
    (250000, 999999, 120000),
    (1000000, float("inf"), 300000),
]


def get_price_per_post(followers: int) -> int:
    for low, high, price in RATE_CARD:
        if low <= followers <= high:
            return price
    return RATE_CARD[-1][2]


class AgentSignal(Enum):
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

    # Trend Scout
    trend_score: float
    trend_topics: List[str]

    # Influencer Intel
    predicted_views: float
    predicted_low: float
    predicted_high: float
    usual_views: float
    intel_confidence: float

    # Campaign Auditor
    anomaly_score: float
    anomaly_type: Optional[str]
    auditor_flagged: bool

    # Combined risk-adjusted utility
    risk_adjusted_views: float
    roi_per_rupee: float
    composite_score: float
    signal: AgentSignal


@dataclass
class AllocationDecision:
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
    allocations: List[AllocationDecision]
    total_allocated: int
    budget: int
    rejected_creators: List[Dict[str, Any]]
    reasoning: str
    agent_contributions: Dict[str, Any]
    what_would_change: List[str]
    disagreements: List[Dict[str, Any]] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    llm_cost_usd: float = 0.0
    llm_model: str = "template-fallback"


DEFAULT_CONSTRAINTS = {
    "min_creators": 4,
    "max_mega": 2,
    "max_posts_per_creator": 3,
    "max_budget_share": 0.35,
    "exclude_usernames": [],
}


class Planner:
    """Planner Agent: Orchestrates Trend Scout, Influencer Intel, and Campaign Auditor."""

    def __init__(
        self,
        session: Session,
        trend_scout: TrendScout,
        influencer_intel: InfluencerIntel,
        campaign_auditor: CampaignAuditor,
        llm_client=None,
    ):
        self.session = session
        self.trend_scout = trend_scout
        self.influencer_intel = influencer_intel
        self.campaign_auditor = campaign_auditor
        self.llm_client = llm_client

    def _merge_constraints(self, custom: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        c = dict(DEFAULT_CONSTRAINTS)
        c["exclude_usernames"] = list(DEFAULT_CONSTRAINTS["exclude_usernames"])
        if custom:
            try:
                if "min_creators" in custom and custom["min_creators"] is not None:
                    c["min_creators"] = max(1, min(20, int(custom["min_creators"])))
                if "max_mega" in custom and custom["max_mega"] is not None:
                    c["max_mega"] = max(0, min(20, int(custom["max_mega"])))
                if "max_posts_per_creator" in custom and custom["max_posts_per_creator"] is not None:
                    c["max_posts_per_creator"] = max(1, min(10, int(custom["max_posts_per_creator"])))
                if "max_budget_share" in custom and custom["max_budget_share"] is not None:
                    share = float(custom["max_budget_share"])
                    if np.isfinite(share):
                        c["max_budget_share"] = max(0.05, min(1.0, share))
            except (TypeError, ValueError):
                pass
            if "exclude_usernames" in custom and custom["exclude_usernames"]:
                c["exclude_usernames"] = [str(u).lower().lstrip("@") for u in custom["exclude_usernames"]]
        return c

    def get_eligible_creators(self, brief: CampaignBrief, as_of_date: datetime) -> List[Creator]:
        """Get creators matching brief with 3+ posts in previous 28 days."""
        brief_topics = json.loads(brief.topics) if brief.topics else []
        avoid_topics = json.loads(brief.avoid_topics) if brief.avoid_topics else []
        cutoff = as_of_date - timedelta(days=28)

        creators = (
            self.session.query(Creator)
            .join(Post)
            .filter(Post.posted_at >= cutoff, Post.posted_at < as_of_date)
            .group_by(Creator.id)
            .having(func.count(Post.id) >= 3)
            .all()
        )

        brief_set = {t.lower() for t in brief_topics}
        avoid_set = {a.lower() for a in avoid_topics}

        filtered = []
        for c in creators:
            recent_posts = (
                self.session.query(Post)
                .filter(Post.creator_id == c.id, Post.posted_at >= cutoff, Post.posted_at < as_of_date)
                .all()
            )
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
        trend_forecasts: List[TopicForecast],
    ) -> List[CreatorAssessment]:
        brief_topics = json.loads(brief.topics) if brief.topics else []
        trend_topics_set = {f.topic for f in trend_forecasts[:20]}
        creator_ids = [c.id for c in creators]

        intel_preds = self.influencer_intel.predict_batch(creator_ids, as_of_date, brief_topics)
        intel_map = {p.creator_id: p for p in intel_preds}

        auditor_results = self.campaign_auditor.run(creator_ids, as_of_date, top_k=len(creator_ids))
        auditor_map = {r.creator_id: r for r in auditor_results}

        assessments: List[CreatorAssessment] = []
        for creator in creators:
            intel = intel_map.get(creator.id)
            audit = auditor_map.get(creator.id)
            price = get_price_per_post(creator.follower_count)

            recent_posts = (
                self.session.query(Post)
                .filter(
                    Post.creator_id == creator.id,
                    Post.posted_at >= as_of_date - timedelta(days=28),
                    Post.posted_at < as_of_date,
                )
                .all()
            )
            creator_topics = set()
            for p in recent_posts:
                try:
                    creator_topics.update(str(t).lower() for t in (json.loads(p.hashtags) if p.hashtags else []))
                except Exception:
                    pass

            overlap = sorted(creator_topics & trend_topics_set)
            trend_score = min(1.0, len(overlap) / max(1, len(trend_topics_set)) * 4.0)
            trend_mult = 1.0 + 0.12 * min(3, len(overlap))

            if intel:
                pred_views = intel.predicted_views
                pred_low = intel.lower_80
                pred_high = intel.upper_80
                usual = intel.usual_views
                intel_conf = intel.coverage_estimate
            else:
                prior_posts = (
                    self.session.query(Post.result_metric)
                    .filter(Post.creator_id == creator.id, Post.posted_at <= as_of_date - timedelta(days=7))
                    .order_by(Post.posted_at.desc())
                    .limit(10)
                    .all()
                )
                usual = float(np.median([r[0] for r in prior_posts])) if prior_posts else 1000.0
                pred_views = usual
                pred_low = usual * 0.5
                pred_high = usual * 1.5
                intel_conf = 0.0

            anomaly_score = audit.anomaly_score if audit else 0.0
            anomaly_type = audit.anomaly_type if audit else None
            flagged = audit.flagged if audit else False

            # Uncertainty-aware expected value: blends median prediction with conformal 10th-percentile floor
            risk_adj_views = 0.65 * pred_views + 0.35 * pred_low
            # Trust multiplier: soft discount for moderate risk, strong penalty for high-confidence anomaly
            if anomaly_score > 0.80:
                trust_mult = 0.05
            elif anomaly_score > 0.65:
                trust_mult = 0.45
            else:
                trust_mult = 1.0

            roi_per_rupee = (risk_adj_views * trend_mult * trust_mult) / max(1, price)
            perf_ratio = min(1.0, (pred_views / max(1.0, usual)) / 2.0) if usual > 0 else 0.5
            composite = 0.45 * perf_ratio + 0.25 * trend_score + 0.30 * (1.0 - min(1.0, anomaly_score))

            if anomaly_score > 0.80:
                signal = AgentSignal.STRONG_AVOID
            elif anomaly_score > 0.65:
                signal = AgentSignal.AVOID
            elif trend_score >= 0.4 and pred_views >= usual:
                signal = AgentSignal.STRONG_BUY
            elif pred_views >= usual * 0.90:
                signal = AgentSignal.BUY
            elif composite >= 0.35:
                signal = AgentSignal.NEUTRAL
            else:
                signal = AgentSignal.AVOID

            assessments.append(CreatorAssessment(
                creator_id=creator.id,
                username=creator.username,
                follower_count=creator.follower_count,
                price_band=creator.price_band or 0,
                price_per_post=price,
                category=creator.category or "unknown",
                trend_score=float(trend_score),
                trend_topics=overlap,
                predicted_views=float(pred_views),
                predicted_low=float(pred_low),
                predicted_high=float(pred_high),
                usual_views=float(usual),
                intel_confidence=float(intel_conf),
                anomaly_score=float(anomaly_score),
                anomaly_type=anomaly_type,
                auditor_flagged=bool(flagged),
                risk_adjusted_views=float(risk_adj_views),
                roi_per_rupee=float(roi_per_rupee),
                composite_score=float(composite),
                signal=signal,
            ))

        # Rank by risk-adjusted expected views per rupee (handles uncertainty & rate card together!)
        assessments.sort(key=lambda x: x.roi_per_rupee, reverse=True)
        return assessments

    def allocate_budget(
        self,
        assessments: List[CreatorAssessment],
        budget: int,
        brief: CampaignBrief,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[AllocationDecision], List[Dict[str, Any]]]:
        """Multi-pass risk-adjusted constrained allocator honoring all hard limits."""
        c = self._merge_constraints(constraints)
        min_creators = int(c["min_creators"])
        max_mega = int(c["max_mega"])
        max_posts = int(c["max_posts_per_creator"])
        max_creator_budget = int(budget * float(c["max_budget_share"]))
        excluded = set(c["exclude_usernames"])

        picks: Dict[int, int] = {}
        assess_map = {a.creator_id: a for a in assessments}
        rejected: List[Dict[str, Any]] = []
        remaining = budget
        mega_count = 0

        # Pass 1: 1 post from top eligible creators by risk-adjusted views/rupee
        for a in assessments:
            if a.username.lower() in excluded:
                rejected.append({
                    "creator_id": a.creator_id,
                    "username": a.username,
                    "follower_count": a.follower_count,
                    "predicted_views": int(a.predicted_views),
                    "price_per_post": a.price_per_post,
                    "anomaly_score": round(a.anomaly_score, 3),
                    "reason": "Excluded by brand manager constraint",
                })
                continue
            if a.signal == AgentSignal.STRONG_AVOID:
                rejected.append({
                    "creator_id": a.creator_id,
                    "username": a.username,
                    "follower_count": a.follower_count,
                    "predicted_views": int(a.predicted_views),
                    "price_per_post": a.price_per_post,
                    "anomaly_score": round(a.anomaly_score, 3),
                    "reason": f"Campaign Auditor strong flag ({a.anomaly_type}, score {a.anomaly_score:.2f})",
                })
                continue
            is_mega = a.follower_count >= 1_000_000
            if is_mega and mega_count >= max_mega:
                rejected.append({
                    "creator_id": a.creator_id,
                    "username": a.username,
                    "follower_count": a.follower_count,
                    "predicted_views": int(a.predicted_views),
                    "price_per_post": a.price_per_post,
                    "anomaly_score": round(a.anomaly_score, 3),
                    "reason": f"Limit reached: max {max_mega} mega-creator(s) (≥1M followers)",
                })
                continue
            if a.price_per_post > min(remaining, max_creator_budget):
                rejected.append({
                    "creator_id": a.creator_id,
                    "username": a.username,
                    "follower_count": a.follower_count,
                    "predicted_views": int(a.predicted_views),
                    "price_per_post": a.price_per_post,
                    "anomaly_score": round(a.anomaly_score, 3),
                    "reason": f"Exceeds remaining/cap budget (₹{a.price_per_post:,}/post)",
                })
                continue

            picks[a.creator_id] = 1
            remaining -= a.price_per_post
            if is_mega:
                mega_count += 1

        # Pass 2 & 3: Add up to max_posts per creator for highest risk-adjusted ROI/rupee
        for _ in range(max_posts - 1):
            added = False
            for a in assessments:
                if a.creator_id not in picks or picks[a.creator_id] >= max_posts:
                    continue
                if a.price_per_post > remaining:
                    continue
                if (picks[a.creator_id] + 1) * a.price_per_post > max_creator_budget:
                    continue
                picks[a.creator_id] += 1
                remaining -= a.price_per_post
                added = True
            if not added:
                break

        # Safety check: guarantee >= min_creators if budget allows
        if len(picks) < min_creators:
            for a in sorted(assessments, key=lambda x: x.price_per_post):
                if len(picks) >= min_creators:
                    break
                if a.creator_id in picks or a.username.lower() in excluded:
                    continue
                if a.signal == AgentSignal.STRONG_AVOID:
                    continue
                is_mega = a.follower_count >= 1_000_000
                if is_mega and mega_count >= max_mega:
                    continue
                if a.price_per_post <= remaining and a.price_per_post <= max_creator_budget:
                    picks[a.creator_id] = 1
                    remaining -= a.price_per_post
                    if is_mega:
                        mega_count += 1

        allocations: List[AllocationDecision] = []
        for cid, n_posts in picks.items():
            a = assess_map[cid]
            allocations.append(AllocationDecision(
                creator_id=cid,
                num_posts=n_posts,
                amount=a.price_per_post * n_posts,
                expected_low=int(round(a.predicted_low * n_posts)),
                expected_high=int(round(a.predicted_high * n_posts)),
                expected_median=int(round(a.predicted_views * n_posts)),
                rank=0,
                reasoning=self._generate_allocation_reasoning(a, n_posts),
            ))

        allocations.sort(key=lambda x: x.expected_median, reverse=True)
        for i, al in enumerate(allocations):
            al.rank = i + 1

        # Rank rejected candidates by predicted views so brand manager sees the *strongest* rejected
        rejected.sort(key=lambda r: r.get("predicted_views", 0), reverse=True)
        return allocations, rejected

    def _collect_disagreements(
        self,
        assessments: List[CreatorAssessment],
        allocated_ids: set,
    ) -> List[Dict[str, Any]]:
        """Identify real, concrete disagreements between the 3 agents and record how Planner settled them."""
        items: List[Dict[str, Any]] = []
        for a in assessments:
            trend_pos = a.trend_score >= 0.25 or len(a.trend_topics) > 0
            intel_pos = a.predicted_views >= a.usual_views * 1.05
            auditor_bad = a.anomaly_score > 0.65
            in_plan = a.creator_id in allocated_ids

            if auditor_bad and (intel_pos or trend_pos):
                items.append({
                    "creator": a.username,
                    "type": "auditor_vs_growth",
                    "trend_signal": f"FAVORS ({', '.join(a.trend_topics[:2])})" if trend_pos else "NEUTRAL",
                    "intel_signal": f"FAVORS ({a.predicted_views:,.0f} vs {a.usual_views:,.0f} usual)" if intel_pos else f"CAUTIOUS ({a.predicted_views:,.0f})",
                    "auditor_signal": f"FLAGS {a.anomaly_type} (score {a.anomaly_score:.2f})",
                    "resolution": "Down-weighted/rejected by Planner" if not in_plan else "Retained at capped risk budget",
                    "winner": "Campaign Auditor",
                    "reason": (
                        f"Anomaly score {a.anomaly_score:.2f} ({a.anomaly_type}) triggers capital protection; "
                        f"risk-adjusted ROI discounted rather than trusting raw upside."
                    ),
                })
            elif trend_pos and not intel_pos:
                items.append({
                    "creator": a.username,
                    "type": "trend_vs_intel",
                    "trend_signal": f"FAVORS ({', '.join(a.trend_topics[:2])})",
                    "intel_signal": f"BELOW USUAL ({a.predicted_views:,.0f} vs {a.usual_views:,.0f} usual)",
                    "auditor_signal": f"CLEAN ({a.anomaly_score:.2f})",
                    "resolution": "Backed at lower rank" if in_plan else "Skipped for higher ROI/rupee",
                    "winner": "Influencer Intel",
                    "reason": (
                        f"Despite matching trending tag(s) {', '.join(a.trend_topics[:2])}, "
                        f"creator-level model projects {a.predicted_views:,.0f} vs usual {a.usual_views:,.0f} views."
                    ),
                })
            elif not trend_pos and intel_pos and (a.predicted_high - a.predicted_low) > a.usual_views * 1.8:
                items.append({
                    "creator": a.username,
                    "type": "high_upside_high_risk",
                    "trend_signal": "NO TREND OVERLAP",
                    "intel_signal": f"UPSIDE ({a.predicted_views:,.0f}, 80% CI {a.predicted_low:,.0f}–{a.predicted_high:,.0f})",
                    "auditor_signal": f"CLEAN ({a.anomaly_score:.2f})",
                    "resolution": "Risk-adjusted via 35% floor weight" if in_plan else "Filtered on risk-adjusted ROI/₹",
                    "winner": "Uncertainty-aware Planner",
                    "reason": (
                        f"Wide conformal 80% interval ({a.predicted_low:,.0f}–{a.predicted_high:,.0f} views); "
                        f"Planner scored on 65% median + 35% lower bound (₹{a.price_per_post:,}/post)."
                    ),
                })
            if len(items) >= 8:
                break
        return items

    def _generate_allocation_reasoning(self, assess: CreatorAssessment, posts: int) -> str:
        reasons = []
        ratio = assess.predicted_views / max(1.0, assess.usual_views)
        reasons.append(
            f"Risk-adj. {assess.risk_adjusted_views:,.0f} views/post ({ratio:.2f}× usual, ₹{assess.price_per_post:,}/post)"
        )
        if assess.trend_topics:
            reasons.append(f"Trends: {', '.join(assess.trend_topics[:2])}")
        if assess.anomaly_score < 0.25:
            reasons.append("Auditor: clean history")
        elif assess.anomaly_score <= 0.65:
            reasons.append(f"Auditor: mild watch ({assess.anomaly_type}, {assess.anomaly_score:.2f})")
        else:
            reasons.append(f"Auditor: discounted ({assess.anomaly_type}, {assess.anomaly_score:.2f})")
        return "; ".join(reasons)

    def generate_plan(
        self,
        brief: CampaignBrief,
        as_of_date: datetime,
        budget: Optional[int] = None,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> PlanOutput:
        budget = int(budget or brief.budget)
        merged_c = self._merge_constraints(constraints)
        logger.info(f"Generating plan for '{brief.name}' at {as_of_date.date()}, budget=₹{budget:,}, constraints={merged_c}")

        trend_forecasts = self.trend_scout.run(as_of_date, top_k=50)
        eligible = self.get_eligible_creators(brief, as_of_date)
        assessments = self.assess_creators(eligible, brief, as_of_date, trend_forecasts)
        allocations, rejected = self.allocate_budget(assessments, budget, brief, constraints=merged_c)

        alloc_ids = {a.creator_id for a in allocations}
        disagreements = self._collect_disagreements(assessments, alloc_ids)
        what_would_change = self._generate_sensitivity_analysis(assessments, allocations, budget, merged_c)
        reasoning, llm_cost_usd, llm_model = self._generate_llm_reasoning(
            brief, as_of_date, budget, allocations, rejected, assessments, trend_forecasts, disagreements
        )

        total_allocated = sum(a.amount for a in allocations)
        return PlanOutput(
            allocations=allocations,
            total_allocated=total_allocated,
            budget=budget,
            rejected_creators=rejected[:12],
            reasoning=reasoning,
            agent_contributions={
                "trend_scout": {
                    "top_topics": [{"topic": f.topic, "growth": round(f.growth_rate, 3)} for f in trend_forecasts[:10]],
                    "method": "Supervised HGBR + Ridge forecaster (frozen pre-test pool)",
                },
                "influencer_intel": {
                    "model": "HGBR + Huber ensemble (42 leak-free + 24 TF-IDF/SVD) + Split-CQR",
                    "predictions_count": len([a for a in assessments if a.intel_confidence > 0]),
                    "avg_interval_width": float(
                        np.mean([a.predicted_high - a.predicted_low for a in assessments if a.intel_confidence > 0])
                    ) if any(a.intel_confidence > 0 for a in assessments) else 0.0,
                },
                "campaign_auditor": {
                    "flagged_count": len([a for a in assessments if a.auditor_flagged]),
                    "anomaly_types": sorted({a.anomaly_type for a in assessments if a.anomaly_type}),
                    "method": "Boxcar LLR spike + p90/p95 gap + TF-IDF topic-swap detector",
                },
                "constraints": merged_c,
            },
            what_would_change=what_would_change,
            disagreements=disagreements,
            constraints=merged_c,
            llm_cost_usd=llm_cost_usd,
            llm_model=llm_model,
        )

    def _generate_llm_reasoning(
        self,
        brief: CampaignBrief,
        as_of_date: datetime,
        budget: int,
        allocations: List[AllocationDecision],
        rejected: List[Dict],
        assessments: List[CreatorAssessment],
        trend_forecasts: List[TopicForecast],
        disagreements: List[Dict[str, Any]],
    ) -> Tuple[str, float, str]:
        from src.llm import LLMClient
        client = self.llm_client if isinstance(self.llm_client, LLMClient) else LLMClient()

        total_alloc = sum(a.amount for a in allocations)
        lines = [
            f"Spending Plan for '{brief.name}' (Budget: ₹{budget:,} | Allocated: ₹{total_alloc:,})",
            f"Plan date: {as_of_date.strftime('%Y-%m-%d')} | Eligible creators: {len(assessments)} | Selected: {len(allocations)}",
            "",
            "TOP ALLOCATIONS:",
        ]
        for a in allocations[:10]:
            creator = self.session.query(Creator).filter(Creator.id == a.creator_id).first()
            uname = creator.username if creator else f"creator_{a.creator_id}"
            lines.append(
                f"  #{a.rank} @{uname} — {a.num_posts} post(s), ₹{a.amount:,} | "
                f"Expected: {a.expected_low:,}–{a.expected_high:,} views (med {a.expected_median:,})"
            )

        if rejected:
            lines.extend(["", "STRONGEST REJECTED CANDIDATES:"])
            for r in rejected[:5]:
                lines.append(f"  - @{r['username']} (pred {r.get('predicted_views', 0):,} views): {r['reason']}")

        lines.extend([
            "",
            "AGENT SUMMARY:",
            f"  Trend Scout: top rising topics — {', '.join(f.topic for f in trend_forecasts[:4]) or 'none'}",
            f"  Influencer Intel: HGBR + Huber + Split-CQR predictions for {len([a for a in assessments if a.intel_confidence > 0])} creators",
            f"  Campaign Auditor: flagged {len([a for a in assessments if a.auditor_flagged])} creator(s) across eligible pool",
            "",
            f"DISAGREEMENTS SETTLED ({len(disagreements)}):",
        ])
        for d in disagreements[:5]:
            lines.append(f"  - @{d['creator']} [{d['winner']}]: {d['reason']}")

        base_summary = "\n".join(lines)
        llm_res = client.complete(
            system_prompt=(
                "You are a concise, honest marketing analytics advisor summarizing a spending plan. "
                "STRICT RULE: Only cite numbers present verbatim in the supplied plan summary. Never invent numbers."
            ),
            user_prompt=(
                "Write 2 crisp paragraphs: (1) why top creators were backed and how uncertainty shaped risk-adjusted sizing, "
                "and (2) how agent disagreements were settled.\n\n" + base_summary
            ),
            max_tokens=320,
        )
        if not llm_res["used_fallback"] and llm_res["text"]:
            return llm_res["text"] + "\n\n---\n" + base_summary, llm_res["cost_usd"], llm_res["model"]
        return base_summary, llm_res["cost_usd"], llm_res["model"]

    def _generate_sensitivity_analysis(
        self,
        assessments: List[CreatorAssessment],
        allocations: List[AllocationDecision],
        budget: int,
        constraints: Dict[str, Any],
    ) -> List[str]:
        changes = []
        allocated = sum(a.amount for a in allocations)
        alloc_ids = {a.creator_id for a in allocations}

        if allocated < budget * 0.95:
            changes.append(f"Unspent buffer of ₹{budget - allocated:,} could fund an additional creator or post if rate tiers fit.")

        for a in assessments:
            if a.creator_id not in alloc_ids and a.signal in (AgentSignal.BUY, AgentSignal.STRONG_BUY):
                changes.append(
                    f"Raising budget by ₹{a.price_per_post:,} or loosening the {constraints['max_mega']}-mega cap could unlock @{a.username} (pred {a.predicted_views:,.0f} views)."
                )
                break

        wide_ci = [a for a in assessments if a.creator_id in alloc_ids and (a.predicted_high - a.predicted_low) > a.usual_views * 2.0]
        if wide_ci:
            changes.append(
                f"{len(wide_ci)} selected creator(s) have wide 80% intervals (>2× usual views); 1–2 fresh uploads would materially narrow their confidence range."
            )

        risky = [a for a in assessments if a.creator_id in alloc_ids and a.anomaly_score > 0.35]
        if risky:
            changes.append(f"{len(risky)} allocated creator(s) have mild audit watch scores (>0.35); verified engagement logs could shift their spend.")

        mega_used = [a for a in assessments if a.creator_id in alloc_ids and a.follower_count >= 1_000_000]
        if mega_used:
            changes.append(f"Capping mega-creators below {len(mega_used)} redistributes ₹{sum(a.price_per_post for a in mega_used):,}+ into mid-tier creators.")

        return changes[:5]

    def answer_followup(
        self,
        brief: CampaignBrief,
        plan: Any,
        question: str,
        as_of_date: datetime,
    ) -> Tuple[str, Optional[PlanOutput]]:
        """Answer a follow-up OR execute a live budget/limit/exclusion edit returning a new PlanOutput."""
        from src.llm import LLMClient
        client = self.llm_client if isinstance(self.llm_client, LLMClient) else LLMClient()

        edits = client.parse_constraint_edit(question)
        if edits:
            existing_c = {}
            if hasattr(plan, "agent_contributions") and isinstance(plan.agent_contributions, dict):
                existing_c = dict(plan.agent_contributions.get("constraints") or {})
            merged_c = self._merge_constraints(existing_c)
            new_budget = int(edits.get("budget", plan.budget))
            for k in ("max_mega", "max_posts_per_creator", "max_budget_share"):
                if k in edits:
                    merged_c[k] = edits[k]
            merged_c = self._merge_constraints(merged_c)
            new_budget = max(50_000, min(10_000_000, int(new_budget)))
            if edits.get("exclude_usernames"):
                ex = set(merged_c.get("exclude_usernames", []))
                ex.update(edits["exclude_usernames"])
                merged_c["exclude_usernames"] = sorted(ex)

            updated_plan = self.generate_plan(brief, as_of_date, budget=new_budget, constraints=merged_c)
            exp_total = sum(a.expected_median for a in updated_plan.allocations)
            changes_txt = ", ".join(f"{k}={v}" for k, v in edits.items())
            top_name = "N/A"
            if updated_plan.allocations:
                tc = self.session.query(Creator).filter(Creator.id == updated_plan.allocations[0].creator_id).first()
                top_name = f"@{tc.username}" if tc else str(updated_plan.allocations[0].creator_id)
            answer = (
                f"Updated plan generated ({changes_txt}): allocates ₹{updated_plan.total_allocated:,} / "
                f"₹{updated_plan.budget:,} across {len(updated_plan.allocations)} creators "
                f"(expected median: {exp_total:,} views). Top pick: {top_name}. "
                f"The plan table above has been updated."
            )
            return answer, updated_plan

        # Non-edit follow-up Q&A
        q = question.lower()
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
            max_tokens=260,
        )
        if not llm_res["used_fallback"] and llm_res["text"]:
            return llm_res["text"], None

        if "why not" in q or "why rejected" in q or "reject" in q:
            for r in (plan.rejected_creators or []):
                uname = r.get("username", "") if isinstance(r, dict) else ""
                if uname and uname.lower() in q:
                    return (
                        f"@{uname} was rejected: {r.get('reason', 'Lower risk-adjusted ROI/₹')} "
                        f"(predicted ~{r.get('predicted_views', 0):,} views at ₹{r.get('price_per_post', 0):,}/post, "
                        f"anomaly score {r.get('anomaly_score', 0):.2f})."
                    ), None
            if plan.rejected_creators:
                top_r = plan.rejected_creators[:3]
                return "Top rejected candidates:\n" + "\n".join(
                    f"- @{r.get('username')}: {r.get('reason')}" for r in top_r
                ), None

        if "disagree" in q or "conflict" in q or "settle" in q:
            dis = getattr(plan, "disagreements", []) or []
            if dis:
                return "Key agent disagreements settled:\n" + "\n".join(
                    f"- @{d['creator']} ({d['winner']} won): {d['reason']}" for d in dis[:4]
                ), None

        if "change" in q:
            items = getattr(plan, "what_would_change", []) or []
            if items:
                return "What would change this plan:\n- " + "\n- ".join(items), None

        if "why" in q and any(w in q for w in ("choose", "select", "pick", "top", "back")):
            if plan.allocations:
                top = plan.allocations[0]
                cid = top["creator_id"] if isinstance(top, dict) else top.creator_id
                rsn = top["reasoning"] if isinstance(top, dict) else top.reasoning
                creator = self.session.query(Creator).filter(Creator.id == cid).first()
                return f"Top pick @{creator.username if creator else cid}: {rsn}", None

        return (
            "Try asking a question or changing a live limit:\n"
            "- \"Cut budget to ₹6,00,000\"\n"
            "- \"Max 1 mega creator\"\n"
            "- \"Max 2 posts per creator\"\n"
            "- \"Exclude @username\"\n"
            "- \"Why not @username?\" or \"What would change the plan?\""
        ), None


def create_planner_agent(
    session: Session,
    trend_scout: TrendScout,
    influencer_intel: InfluencerIntel,
    campaign_auditor: CampaignAuditor,
    llm_client=None,
) -> Planner:
    return Planner(session, trend_scout, influencer_intel, campaign_auditor, llm_client)
