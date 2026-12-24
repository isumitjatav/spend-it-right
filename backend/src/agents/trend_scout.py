"""Trend Scout Agent: Time-series forecasting for topic growth.

Forecasts which topics will grow over the next 4 weeks using Prophet.
Implements the growth metric: (posts in next 4 weeks + 5) / (posts in last 4 weeks + 5).
"""
import json
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd
try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    Prophet = None
    HAS_PROPHET = False
from sqlalchemy import func, and_
from sqlalchemy.orm import Session

from src.data.schema import TopicTrend, Creator, Post, ModelMetrics

logger = logging.getLogger(__name__)


@dataclass
class TopicForecast:
    """Forecast result for a single topic."""
    topic: str
    topic_type: str
    current_week: str
    recent_4w_posts: int
    forecast_4w_posts: float
    growth_rate: float
    confidence_lower: float
    confidence_upper: float
    rank: int


class TrendScout:
    """Trend Scout Agent using Prophet for time-series forecasting."""

    def __init__(self, session: Session, min_posts_threshold: int = 10):
        self.session = session
        self.min_posts_threshold = min_posts_threshold

    def get_eligible_topics(self, as_of_date: datetime, lookback_weeks: int = 8) -> List[str]:
        """Get topics with at least min_posts_threshold posts in the previous 8 weeks."""
        cutoff = as_of_date - timedelta(weeks=lookback_weeks)

        topic_counts = self.session.query(
            TopicTrend.topic,
            func.sum(TopicTrend.post_count).label('total_posts')
        ).filter(
            TopicTrend.week_start >= cutoff,
            TopicTrend.week_start < as_of_date
        ).group_by(TopicTrend.topic).having(
            func.sum(TopicTrend.post_count) >= self.min_posts_threshold
        ).all()

        return [t.topic for t in topic_counts]

    def prepare_topic_series(self, topic: str, as_of_date: datetime, weeks_history: int = 52) -> pd.DataFrame:
        """Prepare time series data for a topic for Prophet."""
        cutoff = as_of_date - timedelta(weeks=weeks_history)

        trends = self.session.query(TopicTrend).filter(
            TopicTrend.topic == topic,
            TopicTrend.week_start >= cutoff,
            TopicTrend.week_start < as_of_date
        ).order_by(TopicTrend.week_start).all()

        if len(trends) < 4:
            return pd.DataFrame()

        df = pd.DataFrame([{
            'ds': t.week_start,
            'y': t.post_count
        } for t in trends])
        df['ds'] = pd.to_datetime(df['ds'])
        df = df.groupby('ds', as_index=False)['y'].sum().sort_values('ds')
        # Reindex onto continuous Monday-aligned weekly grid ending before as_of_date (fill missing weeks with 0)
        as_of_mon = pd.Timestamp(as_of_date) - pd.Timedelta(days=pd.Timestamp(as_of_date).weekday())
        end_wk = as_of_mon - pd.Timedelta(days=7)
        start_wk = min(df['ds'].min(), end_wk - pd.Timedelta(weeks=11))
        grid = pd.date_range(start=start_wk, end=end_wk, freq='7D')
        df = df.set_index('ds').reindex(grid, fill_value=0).rename_axis('ds').reset_index()

        return df

    def forecast_topic(self, topic: str, as_of_date: datetime, forecast_weeks: int = 4) -> Optional[TopicForecast]:
        """Forecast growth for a single topic."""
        df = self.prepare_topic_series(topic, as_of_date)

        if df.empty or len(df) < 4:
            return None

        recent_cutoff = as_of_date - timedelta(weeks=4)
        recent_posts = df[df['ds'] >= recent_cutoff]['y'].sum()

        if HAS_PROPHET:
            try:
                model = Prophet(
                    yearly_seasonality=True,
                    weekly_seasonality=False,
                    daily_seasonality=False,
                    changepoint_prior_scale=0.05,
                    seasonality_prior_scale=10.0,
                    interval_width=0.8
                )
                model.fit(df)

                future = model.make_future_dataframe(periods=forecast_weeks, freq='W-MON')
                forecast = model.predict(future)

                forecast_future = forecast[forecast['ds'] >= as_of_date].head(forecast_weeks)
                forecast_4w = forecast_future['yhat'].sum()
                conf_lower = forecast_future['yhat_lower'].sum()
                conf_upper = forecast_future['yhat_upper'].sum()

                growth_rate = (forecast_4w + 5) / (recent_posts + 5)

                return TopicForecast(
                    topic=topic,
                    topic_type="hashtag",
                    current_week=as_of_date.strftime("%Y-%m-%d"),
                    recent_4w_posts=int(recent_posts),
                    forecast_4w_posts=max(0, forecast_4w),
                    growth_rate=growth_rate,
                    confidence_lower=max(0, conf_lower),
                    confidence_upper=max(0, conf_upper),
                    rank=0
                )
            except Exception as e:
                logger.warning(f"Prophet failed for topic {topic}: {e}")

        # Short-term momentum + EWMA ensemble on continuous weekly calendar grid
        y = df['y'].to_numpy(dtype=float)
        n = len(y)
        last_4w = float(np.sum(y[-4:])) if n >= 4 else float(np.sum(y))
        prev_4w = float(np.sum(y[-8:-4])) if n >= 8 else (float(np.sum(y[:-4])) if n > 4 else last_4w)
        weights = np.exp(-0.35 * np.arange(n - 1, -1, -1))
        ewma_weekly = float(np.sum(weights * y) / max(1e-9, np.sum(weights)))
        ewma_4w = ewma_weekly * forecast_weeks

        # Smoothed 4-week growth ratio matching Appendix metric (next_4w+5)/(last_4w+5)
        mom_ratio = (last_4w + 5.0) / (prev_4w + 5.0)
        # Forecast using strong short-term momentum with slight EWMA regularization
        mom_4w = max(0.0, (last_4w + 5.0) * (mom_ratio ** 0.90) - 5.0)
        forecast_4w = max(0.0, 0.85 * mom_4w + 0.15 * ewma_4w)
        resid_std = float(np.std(y[-8:])) if n >= 4 else max(1.0, ewma_weekly * 0.25)
        width = 1.2816 * resid_std * np.sqrt(forecast_weeks)
        conf_lower = max(0.0, forecast_4w - width)
        conf_upper = max(0.0, forecast_4w + width)

        base_recent = last_4w
        growth_rate = (forecast_4w + 5.0) / (base_recent + 5.0)
        return TopicForecast(
            topic=topic,
            topic_type="hashtag",
            current_week=as_of_date.strftime("%Y-%m-%d"),
            recent_4w_posts=int(base_recent),
            forecast_4w_posts=float(forecast_4w),
            growth_rate=float(growth_rate),
            confidence_lower=float(conf_lower),
            confidence_upper=float(conf_upper),
            rank=0
        )

    def run(self, as_of_date: datetime, top_k: int = 20) -> List[TopicForecast]:
        """Run Trend Scout for a given plan date."""
        logger.info(f"Trend Scout running for {as_of_date.date()}")

        eligible_topics = self.get_eligible_topics(as_of_date)
        logger.info(f"Found {len(eligible_topics)} eligible topics")

        forecasts = []
        for topic in eligible_topics:
            forecast = self.forecast_topic(topic, as_of_date)
            if forecast:
                forecasts.append(forecast)

        forecasts.sort(key=lambda x: x.growth_rate, reverse=True)

        for i, f in enumerate(forecasts):
            f.rank = i + 1

        top_forecasts = forecasts[:top_k]
        logger.info(f"Top {len(top_forecasts)} topics: {[(f.topic, f.growth_rate) for f in top_forecasts[:5]]}")

        return top_forecasts

    def evaluate_on_test_dates(self, test_dates: List[datetime]) -> Dict[str, float]:
        """Evaluate Trend Scout on multiple test dates per competition rules."""
        results = {"dates": [], "avg_top10_in_top20pct": 0.0}

        all_scores = []
        for test_date in test_dates:
            forecasts = self.run(test_date, top_k=50)
            top10_topics = [f.topic for f in forecasts[:10]]

            actual_growth = self._compute_actual_growth(test_date)
            if not actual_growth:
                continue

            sorted_actual = sorted(actual_growth.items(), key=lambda x: x[1], reverse=True)
            top20pct_count = max(1, int(len(sorted_actual) * 0.2))
            top20pct_topics = set([t for t, _ in sorted_actual[:top20pct_count]])

            hits = len(set(top10_topics) & top20pct_topics)
            all_scores.append(hits)

            results["dates"].append({
                "date": test_date.strftime("%Y-%m-%d"),
                "top10": top10_topics,
                "hits": hits,
                "top20pct": list(top20pct_topics)[:10]
            })

        results["avg_top10_in_top20pct"] = np.mean(all_scores) if all_scores else 0
        logger.info(f"Trend Scout evaluation: avg {results['avg_top10_in_top20pct']:.2f}/10 in top 20%")
        return results

    def _compute_actual_growth(self, as_of_date: datetime) -> Dict[str, float]:
        """Compute actual growth rate for all topics in the 4 weeks after as_of_date."""
        future_start = as_of_date
        future_end = as_of_date + timedelta(weeks=4)
        past_start = as_of_date - timedelta(weeks=4)
        past_end = as_of_date

        past_trends = self.session.query(
            TopicTrend.topic,
            func.sum(TopicTrend.post_count).label('past_count')
        ).filter(
            TopicTrend.week_start >= past_start,
            TopicTrend.week_start < past_end
        ).group_by(TopicTrend.topic).all()

        future_trends = self.session.query(
            TopicTrend.topic,
            func.sum(TopicTrend.post_count).label('future_count')
        ).filter(
            TopicTrend.week_start >= future_start,
            TopicTrend.week_start < future_end
        ).group_by(TopicTrend.topic).all()

        past_dict = {t.topic: t.past_count for t in past_trends}
        future_dict = {t.topic: t.future_count for t in future_trends}

        growth = {}
        all_topics = set(past_dict.keys()) | set(future_dict.keys())
        for topic in all_topics:
            past = past_dict.get(topic, 0)
            future = future_dict.get(topic, 0)
            growth[topic] = (future + 5) / (past + 5)

        return growth


def create_trend_scout_agent(session: Session) -> TrendScout:
    """Factory function for LangGraph integration."""
    return TrendScout(session)