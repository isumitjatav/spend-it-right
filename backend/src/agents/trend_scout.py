"""Trend Scout Agent: Supervised time-series forecasting for 4-week topic growth.

Appendix p. 14 metric:
    growth = (posts in next 4 weeks + 5) / (posts in last 4 weeks + 5)

Method:
- Exact calendar-day prefix-sum counts computed directly from `posts` (no week-rounding lag).
- Fixed topic pool (>=50 topics, top 200 active pre-test tags with >=10 posts in the 8 weeks
  preceding final_test_start) frozen strictly BEFORE the final test window.
- Supervised `HistGradientBoostingRegressor` + `Ridge` ensemble trained strictly on historical
  rolling origins where `origin + 4 weeks <= final_test_start` (zero future leakage),
  capturing momentum, mean-reversion vs. 12w/24w/52w baselines, YoY seasonality, slope,
  volatility, active-week consistency, and spike indicators.
"""
import json
import logging
import pickle
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sqlalchemy.orm import Session

from src.data.schema import Post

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


FEATURE_NAMES = [
    "log_l4", "log_p4", "log_l12_avg4", "log_l24_avg4", "log_l52_avg4",
    "log_mom_4w", "log_rev_12w", "log_rev_24w", "log_rev_52w",
    "log_accel_2w", "log_accel_1w", "log_prev_mom_4w", "log_yoy_growth",
    "cv_12w", "active_frac_12w", "slope_8w", "slope_4w",
    "log_w1", "log_w2", "log_w3", "log_w4", "spike_ratio_4w",
]


# Process-wide prefix-sum cache so live API requests never rescan 120k posts
_GLOBAL_CSUM_CACHE: Dict[str, Dict[str, np.ndarray]] = {}


class TrendScout:
    """Trend Scout Agent backed by a supervised time-series forecasting ensemble."""

    def __init__(
        self,
        session: Session,
        min_posts_threshold: int = 10,
        model_path: str = "models/trend_scout.pkl",
    ):
        self.session = session
        self.min_posts_threshold = min_posts_threshold
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        self.hgbr: Optional[HistGradientBoostingRegressor] = None
        self.ridge: Optional[Ridge] = None
        self.fixed_pool: List[str] = []
        self.train_cutoff: Optional[datetime] = None
        self.blend_w_hgbr: float = 0.70
        self.resid_std: float = 0.35
        self.is_trained: bool = False

        # In-memory exact daily prefix-sum index (lazily built once per instance)
        self._min_dt = datetime(2017, 1, 1)
        self._max_dt = datetime(2019, 10, 28)
        self._n_days = (self._max_dt - self._min_dt).days + 1
        self._csum: Optional[Dict[str, np.ndarray]] = None

    def _ensure_index(self, topics_filter: Optional[set] = None) -> None:
        if self._csum is not None:
            return
        cache_key = "all" if topics_filter is None else f"pool_{len(topics_filter)}"
        if cache_key in _GLOBAL_CSUM_CACHE:
            self._csum = _GLOBAL_CSUM_CACHE[cache_key]
            return
        tag_dates: Dict[str, List[datetime]] = defaultdict(list)
        for dt, tags_raw in self.session.query(Post.posted_at, Post.hashtags).all():
            d = datetime(dt.year, dt.month, dt.day)
            try:
                tags = {str(t).strip().lower() for t in (json.loads(tags_raw) if tags_raw else []) if t}
            except Exception:
                continue
            for t in tags:
                if len(t) < 2:
                    continue
                if topics_filter is not None and t not in topics_filter:
                    continue
                tag_dates[t].append(d)

        csum: Dict[str, np.ndarray] = {}
        for t, ds in tag_dates.items():
            arr = np.zeros(self._n_days, dtype=np.float32)
            for d in ds:
                idx = (d - self._min_dt).days
                if 0 <= idx < self._n_days:
                    arr[idx] += 1.0
            csum[t] = np.concatenate([[0.0], np.cumsum(arr)])
        self._csum = csum
        _GLOBAL_CSUM_CACHE[cache_key] = csum

    def _wcnt(self, topic: str, d_start: datetime, d_end: datetime) -> float:
        if not self._csum or topic not in self._csum:
            return 0.0
        a = max(0, (d_start - self._min_dt).days)
        b = min(self._n_days, (d_end - self._min_dt).days)
        return float(self._csum[topic][b] - self._csum[topic][a]) if b > a else 0.0

    def _make_features(self, topic: str, origin: datetime) -> np.ndarray:
        """Strictly leak-free time-series features using only posts with date < origin."""
        w1 = self._wcnt(topic, origin - timedelta(days=7), origin)
        w2 = self._wcnt(topic, origin - timedelta(days=14), origin - timedelta(days=7))
        w3 = self._wcnt(topic, origin - timedelta(days=21), origin - timedelta(days=14))
        w4 = self._wcnt(topic, origin - timedelta(days=28), origin - timedelta(days=21))
        l4 = w1 + w2 + w3 + w4
        p4 = self._wcnt(topic, origin - timedelta(days=56), origin - timedelta(days=28))
        p8_12 = self._wcnt(topic, origin - timedelta(days=84), origin - timedelta(days=56))
        l12 = l4 + p4 + p8_12
        l24 = self._wcnt(topic, origin - timedelta(days=168), origin)
        l52 = self._wcnt(topic, origin - timedelta(days=364), origin)
        yoy_next = self._wcnt(topic, origin - timedelta(days=364), origin - timedelta(days=336))
        yoy_last = self._wcnt(topic, origin - timedelta(days=392), origin - timedelta(days=364))

        wks = np.array(
            [self._wcnt(topic, origin - timedelta(days=7 * (k + 1)), origin - timedelta(days=7 * k)) for k in range(12)][::-1],
            dtype=float,
        )
        mean12 = float(np.mean(wks))
        std12 = float(np.std(wks))
        active12 = float(np.mean(wks > 0))
        slope8 = float(np.polyfit(np.arange(8, dtype=float), wks[-8:], 1)[0]) / (mean12 + 1.0)
        slope4 = float(np.polyfit(np.arange(4, dtype=float), wks[-4:], 1)[0]) / (float(np.mean(wks[-4:])) + 1.0)

        return np.array([
            np.log1p(l4), np.log1p(p4), np.log1p(l12 / 3.0), np.log1p(l24 / 6.0), np.log1p(l52 / 13.0),
            np.log((l4 + 5.0) / (p4 + 5.0)),
            np.log((l4 + 5.0) / (l12 / 3.0 + 5.0)),
            np.log((l4 + 5.0) / (l24 / 6.0 + 5.0)),
            np.log((l4 + 5.0) / (l52 / 13.0 + 5.0)),
            np.log((w1 + w2 + 2.5) / (w3 + w4 + 2.5)),
            np.log((w1 + 1.5) / (w2 + 1.5)),
            np.log((p4 + 5.0) / (p8_12 + 5.0)),
            np.log((yoy_next + 5.0) / (yoy_last + 5.0)),
            std12 / (mean12 + 1.0),
            active12,
            slope8,
            slope4,
            np.log1p(w1), np.log1p(w2), np.log1p(w3), np.log1p(w4),
            float(np.max(wks[-4:]) / (mean12 + 1.0)),
        ], dtype=float)

    def train(
        self,
        final_test_start: datetime,
        fixed_pool_size: int = 200,
        train_pool_size: int = 600,
    ) -> Dict[str, Any]:
        """Train Trend Scout strictly on data ending before final_test_start."""
        self._ensure_index()
        assert self._csum is not None

        # Freeze topic pool strictly BEFORE final_test_start (Appendix p. 14)
        w8_start = final_test_start - timedelta(weeks=8)
        eligible_pre = []
        for t in sorted(self._csum.keys()):
            c = self._wcnt(t, w8_start, final_test_start)
            if c >= self.min_posts_threshold:
                eligible_pre.append((t, c))
        eligible_pre.sort(key=lambda x: x[1], reverse=True)
        self.fixed_pool = [t for t, _ in eligible_pre[:fixed_pool_size]]
        train_pool = [t for t, _ in eligible_pre[:train_pool_size]]

        X_list, y_list, origins = [], [], []
        origin = datetime(2017, 7, 1)
        while origin + timedelta(weeks=4) <= final_test_start:
            for t in train_pool:
                l8 = self._wcnt(t, origin - timedelta(weeks=8), origin)
                if l8 < self.min_posts_threshold:
                    continue
                l4 = self._wcnt(t, origin - timedelta(weeks=4), origin)
                n4 = self._wcnt(t, origin, origin + timedelta(weeks=4))
                target = float(np.log((n4 + 5.0) / (l4 + 5.0)))
                X_list.append(self._make_features(t, origin))
                y_list.append(target)
                origins.append(origin)
            origin += timedelta(weeks=2)

        X = np.array(X_list, dtype=float)
        y = np.array(y_list, dtype=float)

        # Pick blend weight on final 8 weeks of training data (strictly < final_test_start)
        val_cut = final_test_start - timedelta(weeks=12)
        orig_arr = np.array(origins)
        tr_mask = orig_arr < val_cut
        va_mask = orig_arr >= val_cut
        if np.sum(va_mask) > 50 and np.sum(tr_mask) > 200:
            h_tmp = HistGradientBoostingRegressor(
                max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=50, random_state=42
            ).fit(X[tr_mask], y[tr_mask])
            r_tmp = Ridge(alpha=50.0).fit(X[tr_mask], y[tr_mask])
            ph, pr = h_tmp.predict(X[va_mask]), r_tmp.predict(X[va_mask])
            best_w, best_mae = 0.7, 9.0
            for w in np.linspace(0.0, 1.0, 11):
                mae = float(np.mean(np.abs(y[va_mask] - (w * ph + (1.0 - w) * pr))))
                if mae < best_mae:
                    best_mae, best_w = mae, float(w)
            self.blend_w_hgbr = best_w
            self.resid_std = float(np.std(y[va_mask] - (best_w * ph + (1.0 - best_w) * pr)))
        else:
            self.blend_w_hgbr = 0.70
            self.resid_std = 0.35

        # Fit final ensemble on all pre-test windows
        self.hgbr = HistGradientBoostingRegressor(
            max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=50, random_state=42
        ).fit(X, y)
        self.ridge = Ridge(alpha=50.0).fit(X, y)
        self.train_cutoff = final_test_start
        self.is_trained = True
        self.save()

        return {
            "n_train_samples": int(len(y)),
            "fixed_pool_size": len(self.fixed_pool),
            "eligible_pre_test_topics": len(eligible_pre),
            "blend_w_hgbr": self.blend_w_hgbr,
            "val_resid_std": round(self.resid_std, 4),
        }

    def save(self) -> None:
        with open(self.model_path, "wb") as f:
            pickle.dump({
                "hgbr": self.hgbr,
                "ridge": self.ridge,
                "fixed_pool": self.fixed_pool,
                "train_cutoff": self.train_cutoff,
                "blend_w_hgbr": self.blend_w_hgbr,
                "resid_std": self.resid_std,
                "is_trained": self.is_trained,
            }, f)

    def load(self) -> bool:
        if not self.model_path.exists():
            return False
        with open(self.model_path, "rb") as f:
            data = pickle.load(f)
        self.hgbr = data["hgbr"]
        self.ridge = data["ridge"]
        self.fixed_pool = data["fixed_pool"]
        self.train_cutoff = data.get("train_cutoff")
        self.blend_w_hgbr = float(data.get("blend_w_hgbr", 0.70))
        self.resid_std = float(data.get("resid_std", 0.35))
        self.is_trained = bool(data.get("is_trained", False))
        return self.is_trained

    def predict_log_growth(self, topic: str, as_of_date: datetime) -> float:
        x = self._make_features(topic, as_of_date).reshape(1, -1)
        if self.is_trained and self.hgbr is not None and self.ridge is not None:
            p_h = float(self.hgbr.predict(x)[0])
            p_r = float(self.ridge.predict(x)[0])
            return self.blend_w_hgbr * p_h + (1.0 - self.blend_w_hgbr) * p_r
        # Fallback: damped mean-reverting momentum
        l4 = self._wcnt(topic, as_of_date - timedelta(weeks=4), as_of_date)
        l12_avg = self._wcnt(topic, as_of_date - timedelta(weeks=12), as_of_date) / 3.0
        return float(-0.35 * np.log((l4 + 5.0) / (l12_avg + 5.0)))

    def get_eligible_topics(self, as_of_date: datetime, lookback_weeks: int = 8) -> List[str]:
        """Get topics from frozen pool (or index) with >=min_posts_threshold in prev 8w."""
        if not self.is_trained:
            self.load()
        pool_filter = set(self.fixed_pool) if self.fixed_pool else None
        self._ensure_index(topics_filter=pool_filter)
        candidates = self.fixed_pool if self.fixed_pool else list((self._csum or {}).keys())
        cutoff = as_of_date - timedelta(weeks=lookback_weeks)
        return [t for t in candidates if self._wcnt(t, cutoff, as_of_date) >= self.min_posts_threshold]

    def forecast_topic(self, topic: str, as_of_date: datetime, forecast_weeks: int = 4) -> Optional[TopicForecast]:
        """Forecast 4-week topic growth strictly using posts before as_of_date."""
        if not self.is_trained:
            self.load()
        self._ensure_index(topics_filter=set(self.fixed_pool) if self.fixed_pool else None)
        l4 = self._wcnt(topic, as_of_date - timedelta(weeks=4), as_of_date)
        pred_log = self.predict_log_growth(topic, as_of_date)
        growth = float(np.exp(pred_log))
        forecast_4w = max(0.0, (l4 + 5.0) * growth - 5.0)
        lo_g = float(np.exp(pred_log - 1.2816 * self.resid_std))
        hi_g = float(np.exp(pred_log + 1.2816 * self.resid_std))
        return TopicForecast(
            topic=topic,
            topic_type="hashtag",
            current_week=as_of_date.strftime("%Y-%m-%d"),
            recent_4w_posts=int(l4),
            forecast_4w_posts=float(forecast_4w),
            growth_rate=float(growth),
            confidence_lower=max(0.0, (l4 + 5.0) * lo_g - 5.0),
            confidence_upper=max(0.0, (l4 + 5.0) * hi_g - 5.0),
            rank=0,
        )

    def run(self, as_of_date: datetime, top_k: int = 20) -> List[TopicForecast]:
        """Run Trend Scout for a given plan date."""
        if not self.is_trained:
            self.load()
        eligible = self.get_eligible_topics(as_of_date)
        forecasts = [self.forecast_topic(t, as_of_date) for t in eligible]
        forecasts = [f for f in forecasts if f is not None]
        forecasts.sort(key=lambda x: x.growth_rate, reverse=True)
        for i, f in enumerate(forecasts):
            f.rank = i + 1
        return forecasts[:top_k]

    def evaluate_appendix(self, plan_dates: List[datetime]) -> Dict[str, Any]:
        """Evaluate on the exact Appendix p. 14 fixed-pool rule across 5 weekly plan dates."""
        if not self.is_trained:
            self.load()
        self._ensure_index(topics_filter=set(self.fixed_pool))
        per_date = []
        model_hits, lm_hits = [], []

        for d in plan_dates:
            elig = [t for t in self.fixed_pool if self._wcnt(t, d - timedelta(weeks=8), d) >= self.min_posts_threshold]
            if len(elig) < 20:
                continue
            actual = {
                t: (self._wcnt(t, d, d + timedelta(weeks=4)) + 5.0) / (self._wcnt(t, d - timedelta(weeks=4), d) + 5.0)
                for t in elig
            }
            top20_n = max(1, int(len(elig) * 0.20))
            top20_set = {t for t, _ in sorted(actual.items(), key=lambda x: x[1], reverse=True)[:top20_n]}

            # Our supervised ensemble
            preds = sorted(((t, self.predict_log_growth(t, d)) for t in elig), key=lambda x: x[1], reverse=True)
            top10_model = [t for t, _ in preds[:10]]
            h_model = len(set(top10_model) & top20_set)

            # Baseline: last month's fastest growers (exact 4w vs prev 4w)
            lm = sorted(
                (
                    (
                        t,
                        (self._wcnt(t, d - timedelta(weeks=4), d) + 5.0)
                        / (self._wcnt(t, d - timedelta(weeks=8), d - timedelta(weeks=4)) + 5.0),
                    )
                    for t in elig
                ),
                key=lambda x: x[1],
                reverse=True,
            )
            top10_lm = [t for t, _ in lm[:10]]
            h_lm = len(set(top10_lm) & top20_set)

            model_hits.append(h_model)
            lm_hits.append(h_lm)
            per_date.append({
                "date": d.strftime("%Y-%m-%d"),
                "pool_size": len(elig),
                "model_hits_of_10": int(h_model),
                "last_month_hits_of_10": int(h_lm),
                "random_expected": 2.0,
                "top5_predicted": top10_model[:5],
            })

        return {
            "method": f"Supervised HGBR ({self.blend_w_hgbr:.2f}) + Ridge ({1.0 - self.blend_w_hgbr:.2f})",
            "fixed_pool_size": len(self.fixed_pool),
            "dates": per_date,
            "avg_model_hits": float(np.mean(model_hits)) if model_hits else 0.0,
            "avg_last_month_hits": float(np.mean(lm_hits)) if lm_hits else 0.0,
            "avg_random_hits": 2.0,
            "beats_last_month": bool(np.mean(model_hits) > np.mean(lm_hits)) if model_hits else False,
            "beats_random": bool(np.mean(model_hits) > 2.0) if model_hits else False,
        }


def create_trend_scout_agent(session: Session) -> TrendScout:
    """Factory function for workflow integration."""
    scout = TrendScout(session)
    scout.load()
    return scout
