"""SQLite schema for Spend It Right data pipeline."""
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, ForeignKey, Index, Text, Boolean, BigInteger
)
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

Base = declarative_base()


class Creator(Base):
    """Creator profile with follower count and metadata."""
    __tablename__ = "creators"

    id = Column(Integer, primary_key=True)
    platform_id = Column(String(100), unique=True, nullable=False)
    platform = Column(String(20), nullable=False)
    username = Column(String(200))
    display_name = Column(String(200))
    follower_count = Column(BigInteger, nullable=False)
    follower_count_date = Column(DateTime, nullable=False)
    category = Column(String(50))
    price_band = Column(Integer)
    is_unseen = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    posts = relationship("Post", back_populates="creator", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_creator_platform_followers", "platform", "follower_count"),
        Index("ix_creator_category", "category"),
    )


class Post(Base):
    """Individual post with performance metrics."""
    __tablename__ = "posts"

    id = Column(Integer, primary_key=True)
    creator_id = Column(Integer, ForeignKey("creators.id"), nullable=False)
    platform_post_id = Column(String(100), unique=True, nullable=False)
    caption = Column(Text)
    hashtags = Column(Text)
    posted_at = Column(DateTime, nullable=False)
    views = Column(BigInteger, default=0)
    likes = Column(BigInteger, default=0)
    comments = Column(BigInteger, default=0)
    shares = Column(BigInteger, default=0)
    saves = Column(BigInteger, default=0)
    engagement_rate = Column(Float)
    result_metric = Column(BigInteger, nullable=False)
    is_altered = Column(Boolean, default=False)
    alteration_type = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)

    creator = relationship("Creator", back_populates="posts")

    __table_args__ = (
        Index("ix_post_creator_date", "creator_id", "posted_at"),
        Index("ix_post_date", "posted_at"),
    )


class TopicTrend(Base):
    """Topic-level time series for Trend Scout."""
    __tablename__ = "topic_trends"

    id = Column(Integer, primary_key=True)
    topic = Column(String(200), nullable=False)
    topic_type = Column(String(20))
    week_start = Column(DateTime, nullable=False)
    post_count = Column(Integer, default=0)
    total_views = Column(BigInteger, default=0)
    avg_views = Column(Float)
    growth_rate = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_topic_week", "topic", "week_start"),
    )


class CampaignBrief(Base):
    """Campaign brief from brand manager."""
    __tablename__ = "campaign_briefs"

    id = Column(Integer, primary_key=True)
    name = Column(String(200), nullable=False)
    brand = Column(String(200))
    goal = Column(String(100))
    audience = Column(Text)
    topics = Column(Text)
    avoid_topics = Column(Text)
    budget = Column(Integer, default=1000000)
    created_at = Column(DateTime, default=datetime.utcnow)

    plans = relationship("SpendingPlan", back_populates="brief")


class SpendingPlan(Base):
    """Generated spending plan with allocations."""
    __tablename__ = "spending_plans"

    id = Column(Integer, primary_key=True)
    brief_id = Column(Integer, ForeignKey("campaign_briefs.id"), nullable=False)
    plan_date = Column(DateTime, nullable=False)
    total_budget = Column(Integer)
    allocated_budget = Column(Integer)
    status = Column(String(20), default="draft")
    reasoning = Column(Text)
    agent_outputs = Column(Text)
    rejected_creators = Column(Text)
    what_would_change = Column(Text)
    llm_cost_usd = Column(Float, default=0.0)
    llm_model = Column(String(100), default="template-fallback")
    latency_ms = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)

    brief = relationship("CampaignBrief", back_populates="plans")
    allocations = relationship("PlanAllocation", back_populates="plan", cascade="all, delete-orphan")


class PlanAllocation(Base):
    """Individual creator allocation in a plan."""
    __tablename__ = "plan_allocations"

    id = Column(Integer, primary_key=True)
    plan_id = Column(Integer, ForeignKey("spending_plans.id"), nullable=False)
    creator_id = Column(Integer, ForeignKey("creators.id"), nullable=False)
    num_posts = Column(Integer, default=1)
    amount = Column(Integer, nullable=False)
    expected_low = Column(BigInteger)
    expected_high = Column(BigInteger)
    expected_median = Column(BigInteger)
    rank = Column(Integer)
    rejection_reason = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

    plan = relationship("SpendingPlan", back_populates="allocations")
    creator = relationship("Creator")


class ModelMetrics(Base):
    """Track model performance for baselines comparison."""
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True)
    model_name = Column(String(100), nullable=False)
    metric_name = Column(String(100), nullable=False)
    value = Column(Float, nullable=False)
    dataset = Column(String(50))
    split_date = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_metrics_model_dataset", "model_name", "dataset"),
    )