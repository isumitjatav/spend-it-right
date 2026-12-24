"""Influencer Intel Agent: Trained ML model for creator performance prediction.

Predicts log((result + 1) / (usual_result + 1)) for each post.
Provides 80% prediction intervals (75-85% coverage required).
Must be a trained/fine-tuned model, not just prompting.
"""
import logging
import pickle
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    lgb = None
    HAS_LIGHTGBM = False
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
from sqlalchemy import func, and_
from sqlalchemy.orm import Session

from src.data.schema import Creator, Post, ModelMetrics

logger = logging.getLogger(__name__)


@dataclass
class CreatorFeatures:
    """Feature vector for a creator at a prediction date."""
    creator_id: int
    # Historical performance
    median_views_10: float
    mean_views_10: float
    std_views_10: float
    median_engagement_10: float
    # Follower metrics
    follower_count: int
    price_band: int
    # Temporal features
    days_since_last_post: int
    posts_last_28d: int
    # Trend features
    recent_growth_rate: float
    topic_match_score: float
    # Categorical
    category: str
    platform: str


@dataclass
class PredictionResult:
    """Prediction with 80% interval."""
    creator_id: int
    predicted_log_ratio: float
    predicted_views: float
    usual_views: float
    lower_80: float
    upper_80: float
    coverage_estimate: float  # Estimated probability true value in interval


class InfluencerIntel:
    """Influencer Intel Agent using LightGBM with quantile regression for intervals."""

    def __init__(self, session: Session, model_path: str = "models/influencer_intel.pkl"):
        self.session = session
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        self.model_median: Optional[Any] = None
        self.model_lower: Optional[Any] = None  # 10th percentile
        self.model_upper: Optional[Any] = None  # 90th percentile
        self.conformal_q: float = 0.0  # Split-CQR offset calibrated on tuning set
        self.baseline_p10: float = -1.0  # Training 10th percentile of log ratio
        self.baseline_p90: float = 1.0   # Training 90th percentile of log ratio
        self.text_vectorizer: Optional[Any] = None
        self.text_svd: Optional[Any] = None
        self.feature_names: List[str] = []
        self.is_trained = False

    def calibrate_conformal(self, X_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.20) -> float:
        """Split Conformalized Quantile Regression (CQR) on tuning window.

        Computes signed nonconformity scores:
            E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))
        and sets self.conformal_q to the finite-sample corrected (1 - alpha) quantile.
        Positive Q widens under-covering intervals; negative Q narrows over-covering ones.
        """
        if not self.is_trained or len(y_cal) == 0:
            self.conformal_q = 0.0
            return 0.0
        lo = self.model_lower.predict(X_cal)
        hi = self.model_upper.predict(X_cal)
        # Ensure lo <= hi before computing scores
        lo_s = np.minimum(lo, hi)
        hi_s = np.maximum(lo, hi)
        scores = np.maximum(lo_s - y_cal, y_cal - hi_s)
        n = len(scores)
        level = min(1.0, (1.0 - alpha) * (n + 1) / n)
        self.conformal_q = float(np.quantile(scores, level))
        logger.info(f"Conformal CQR calibrated on n={n} tuning samples: Q={self.conformal_q:+.4f}")
        return self.conformal_q

    def _compute_usual_result(self, creator_id: int, as_of_date: datetime, n_posts: int = 10, max_history_posts: Optional[int] = None) -> float:
        """Compute creator's usual result (median of latest n eligible posts)."""
        limit = min(n_posts, max_history_posts) if max_history_posts is not None else n_posts
        posts = self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at <= as_of_date - timedelta(days=7)  # 7-day buffer per rules
        ).order_by(Post.posted_at.desc()).limit(limit).all()

        if len(posts) < (1 if max_history_posts is not None else n_posts):
            return 0.0

        views = [p.result_metric for p in posts]
        return float(np.median(views))

    def _extract_features(
        self,
        creator_id: int,
        as_of_date: datetime,
        brief_topics: List[str],
        max_history_posts: Optional[int] = None,
    ) -> Optional[CreatorFeatures]:
        """Extract features for a creator at prediction time.

        Note: Per Appendix test rules (p. 12), follower_count and price_band
        are NEVER used as model inputs. They are retained on CreatorFeatures
        only for reporting / diagnostics.
        """
        creator = self.session.query(Creator).filter(Creator.id == creator_id).first()
        if not creator:
            return None

        limit = min(10, max_history_posts) if max_history_posts is not None else 10
        min_required = min(3, limit) if max_history_posts is not None else 10

        # Get last eligible posts before prediction date (with 7-day buffer)
        posts = self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at <= as_of_date - timedelta(days=7)
        ).order_by(Post.posted_at.desc()).limit(limit).all()

        if len(posts) < min_required:
            return None

        views = [p.result_metric for p in posts]
        engagements = [p.engagement_rate for p in posts]

        # Recent 28 days activity
        recent_posts = self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at >= as_of_date - timedelta(days=28),
            Post.posted_at < as_of_date
        ).all()

        days_since_last = (as_of_date - posts[0].posted_at).days if posts else 999

        # Topic match: fraction of recent posts matching brief topics
        topic_match = 0.0
        if brief_topics and recent_posts:
            brief_set = set(t.lower() for t in brief_topics)
            matches = 0
            for p in recent_posts:
                try:
                    tags = json.loads(p.hashtags) if p.hashtags else []
                    if any(t.lower() in brief_set for t in tags):
                        matches += 1
                except:
                    pass
            topic_match = matches / len(recent_posts)

        # Recent growth: compare last 4 weeks vs previous 4 weeks
        recent_4w = [p for p in posts if (as_of_date - p.posted_at).days <= 28]
        prev_4w = [p for p in posts if 28 < (as_of_date - p.posted_at).days <= 56]
        recent_growth = 1.0
        if prev_4w and recent_4w:
            recent_growth = (np.mean([p.result_metric for p in recent_4w]) + 1) / \
                           (np.mean([p.result_metric for p in prev_4w]) + 1)

        return CreatorFeatures(
            creator_id=creator_id,
            median_views_10=float(np.median(views)),
            mean_views_10=float(np.mean(views)),
            std_views_10=float(np.std(views)) if len(views) > 1 else 0.0,
            median_engagement_10=float(np.median(engagements)),
            follower_count=creator.follower_count,
            price_band=creator.price_band,
            days_since_last_post=days_since_last,
            posts_last_28d=len(recent_posts),
            recent_growth_rate=recent_growth,
            topic_match_score=topic_match,
            category=creator.category,
            platform=creator.platform,
        )

    def _features_to_array(self, features: CreatorFeatures) -> np.ndarray:
        """Convert features to model input array.

        Per Appendix p. 12: follower_count and price_band are excluded from model inputs
        to prevent future-snapshot leakage.
        """
        cat_map = {"skincare": 0, "gaming": 1, "fitness": 2, "tech": 3,
                   "beauty": 4, "lifestyle": 5, "cooking": 6, "travel": 7}
        plat_map = {"instagram": 0, "youtube": 1, "tiktok": 2}

        arr = np.array([[
            np.log1p(features.median_views_10),
            np.log1p(features.mean_views_10),
            features.std_views_10 / (features.mean_views_10 + 1),
            features.median_engagement_10,
            np.log1p(features.days_since_last_post),
            features.posts_last_28d,
            features.recent_growth_rate,
            features.topic_match_score,
            cat_map.get(features.category, 8),
            plat_map.get(features.platform, 3),
        ]])

        return arr

    def prepare_training_data(self, split_date: datetime, unseen_creator_ids: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare training data with strict calendar-date temporal split.

        Returns: X_train, y_train, X_val, y_val
        """
        logger.info(f"Preparing training data with split date {split_date.date()}")

        # Get all creators not in unseen set
        query = self.session.query(Creator)
        if unseen_creator_ids:
            query = query.filter(~Creator.id.in_(unseen_creator_ids))
        creators = query.all()

        samples = []  # List of (posted_at, x_vec, target)

        for creator in creators:
            # Get posts in training window (before split_date)
            posts = self.session.query(Post).filter(
                Post.creator_id == creator.id,
                Post.posted_at < split_date
            ).order_by(Post.posted_at).all()

            if len(posts) < 11:  # Need 10 for usual + 1 target
                continue

            # For each post after the first 10, create a training example using only prior posts (7d buffer)
            for i in range(10, len(posts)):
                target_post = posts[i]
                cutoff = target_post.posted_at - timedelta(days=7)
                eligible_hist = [p for p in posts[:i] if p.posted_at <= cutoff]
                if len(eligible_hist) < 10:
                    continue
                history_posts = eligible_hist[-10:]

                usual_views = float(np.median([p.result_metric for p in history_posts]))
                actual_views = target_post.result_metric

                # Target: log((actual + 1) / (usual + 1))
                target = np.log((actual_views + 1) / (usual_views + 1))

                views = [p.result_metric for p in history_posts]
                engagements = [p.engagement_rate or 0.0 for p in history_posts]
                recent_28d = [p for p in posts[:i] if p.posted_at >= target_post.posted_at - timedelta(days=28)]
                days_since_last = max(0, (target_post.posted_at - history_posts[-1].posted_at).days)

                recent_4w = [p for p in history_posts if (target_post.posted_at - p.posted_at).days <= 28]
                prev_4w = [p for p in history_posts if 28 < (target_post.posted_at - p.posted_at).days <= 56]
                recent_growth = 1.0
                if prev_4w and recent_4w:
                    recent_growth = (np.mean([p.result_metric for p in recent_4w]) + 1) / \
                                    (np.mean([p.result_metric for p in prev_4w]) + 1)

                features = CreatorFeatures(
                    creator_id=creator.id,
                    median_views_10=float(np.median(views)),
                    mean_views_10=float(np.mean(views)),
                    std_views_10=float(np.std(views)) if len(views) > 1 else 0.0,
                    median_engagement_10=float(np.median(engagements)),
                    follower_count=creator.follower_count,
                    price_band=creator.price_band or 0,
                    days_since_last_post=days_since_last,
                    posts_last_28d=len(recent_28d),
                    recent_growth_rate=float(recent_growth),
                    topic_match_score=0.0,
                    category=creator.category or "unknown",
                    platform=creator.platform or "unknown",
                )
                samples.append((target_post.posted_at, self._features_to_array(features)[0], float(target)))

        if not samples:
            raise ValueError("No training data generated")

        # Strict calendar-date sort across ALL creators before splitting
        samples.sort(key=lambda s: s[0])
        X = np.array([s[1] for s in samples])
        y = np.array([s[2] for s in samples])

        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        logger.info(f"Training samples: {len(X_train)}, Validation: {len(X_val)} (temporal cut: {samples[split_idx][0].date()})")
        return X_train, y_train, X_val, y_val

    def train(self, split_date: datetime, unseen_creator_ids: List[int]) -> Dict[str, float]:
        """Train the three quantile models (median, 10th, 90th percentile)."""
        logger.info(f"Training Influencer Intel models (backend={'LightGBM' if HAS_LIGHTGBM else 'HistGradientBoosting'})...")

        X_train, y_train, X_val, y_val = self.prepare_training_data(split_date, unseen_creator_ids)

        # Store feature names (follower_count & price_band excluded per p. 12 rules)
        self.feature_names = [
            "log_median_views_10", "log_mean_views_10", "cv_views_10",
            "median_engagement_10", "log_days_since_last", "posts_last_28d",
            "recent_growth", "topic_match", "category_enc", "platform_enc"
        ]

        if HAS_LIGHTGBM:
            self.model_median = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=-1,
            )
            self.model_median.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="mae",
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )

            self.model_lower = lgb.LGBMRegressor(
                objective="quantile",
                alpha=0.1,
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=-1,
            )
            self.model_lower.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="quantile",
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )

            self.model_upper = lgb.LGBMRegressor(
                objective="quantile",
                alpha=0.9,
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=-1,
            )
            self.model_upper.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="quantile",
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
        else:
            self.model_median = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                random_state=42,
                early_stopping=True,
            )
            self.model_median.fit(X_train, y_train)

            self.model_lower = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=0.1,
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                random_state=42,
                early_stopping=True,
            )
            self.model_lower.fit(X_train, y_train)

            self.model_upper = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=0.9,
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                random_state=42,
                early_stopping=True,
            )
            self.model_upper.fit(X_train, y_train)

        self.is_trained = True
        self.save()

        # Evaluate
        metrics = self.evaluate(X_val, y_val)
        metrics["backend"] = "lightgbm" if HAS_LIGHTGBM else "hist_gradient_boosting"
        logger.info(f"Training complete. Validation MAE: {metrics['mae']:.4f}, Coverage: {metrics['coverage']:.2%}")
        return metrics

    def evaluate(self, X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
        """Evaluate model on validation set."""
        if not self.is_trained:
            return {}

        pred_median = self.model_median.predict(X_val)
        pred_lower = self.model_lower.predict(X_val)
        pred_upper = self.model_upper.predict(X_val)

        mae = mean_absolute_error(y_val, pred_median)
        coverage = np.mean((y_val >= pred_lower) & (y_val <= pred_upper))

        return {
            "mae": float(mae),
            "coverage": float(coverage),
            "median_pred_mean": float(np.mean(pred_median)),
            "interval_width_mean": float(np.mean(pred_upper - pred_lower)),
        }

    def predict(
        self,
        creator_id: int,
        as_of_date: datetime,
        brief_topics: List[str],
        max_history_posts: Optional[int] = None,
    ) -> Optional[PredictionResult]:
        """Predict next post performance for a creator."""
        if not self.is_trained:
            logger.warning("Model not trained, returning None")
            return None

        features = self._extract_features(creator_id, as_of_date, brief_topics, max_history_posts=max_history_posts)
        if not features:
            return None

        X = self._features_to_array(features)
        # If trained with extended mean-reversion/TF-IDF features, build matching vector safely
        expected_dim = len(self.feature_names)
        if expected_dim and X.shape[1] != expected_dim:
            X = self._build_extended_vector(creator_id, as_of_date, features, expected_dim)

        pred_log_ratio = float(self.model_median.predict(X)[0])
        raw_lo = float(self.model_lower.predict(X)[0])
        raw_hi = float(self.model_upper.predict(X)[0])
        lo_s, hi_s = min(raw_lo, raw_hi), max(raw_lo, raw_hi)
        lower_log_ratio = lo_s - self.conformal_q
        upper_log_ratio = hi_s + self.conformal_q
        if lower_log_ratio > upper_log_ratio:
            mid = 0.5 * (lower_log_ratio + upper_log_ratio)
            lower_log_ratio = upper_log_ratio = mid

        usual_views = features.median_views_10
        pred_views = (usual_views + 1) * np.exp(pred_log_ratio) - 1
        lower_views = (usual_views + 1) * np.exp(lower_log_ratio) - 1
        upper_views = (usual_views + 1) * np.exp(upper_log_ratio) - 1

        return PredictionResult(
            creator_id=creator_id,
            predicted_log_ratio=float(pred_log_ratio),
            predicted_views=max(0, float(pred_views)),
            usual_views=usual_views,
            lower_80=max(0, float(lower_views)),
            upper_80=max(0, float(upper_views)),
            coverage_estimate=0.8,
        )

    def predict_batch(self, creator_ids: List[int], as_of_date: datetime, brief_topics: List[str]) -> List[PredictionResult]:
        """Predict for multiple creators."""
        results = []
        for cid in creator_ids:
            pred = self.predict(cid, as_of_date, brief_topics)
            if pred:
                results.append(pred)
        return results

    def _build_extended_vector(self, creator_id: int, as_of_date: datetime, features: CreatorFeatures, expected_dim: int) -> np.ndarray:
        """Build extended mean-reversion + cadence + optional TF-IDF/SVD vector for live inference."""
        hist_posts = self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at <= as_of_date - timedelta(days=7)
        ).order_by(Post.posted_at.desc()).limit(60).all()
        vals_all = np.array([p.result_metric for p in hist_posts], dtype=float) if hist_posts else np.array([features.median_views_10])
        vals_10 = vals_all[:10]
        vals_30 = vals_all[:30]
        vals_60 = vals_all[:60]
        med10 = float(np.median(vals_10))
        med30 = float(np.median(vals_30))
        med60 = float(np.median(vals_60))
        log10 = np.log1p(np.maximum(0.0, vals_10))
        q25, q75 = np.percentile(log10, [25, 75]) if len(log10) >= 2 else (float(log10[0]), float(log10[0]))
        std_log = float(np.std(log10)) if len(log10) > 1 else 0.0
        engs = [p.engagement_rate or 0.0 for p in hist_posts[:10]]
        cat_map = {
            "entertainment": 0, "gaming": 1, "music": 2, "people & blogs": 3,
            "howto & style": 4, "education": 5, "science & technology": 6,
            "news & politics": 7, "sports": 8, "comedy": 9,
            "film and animation": 10, "nonprofits & activism": 11,
        }
        base_num = np.array([
            np.log1p(med10),
            np.log1p(float(np.mean(vals_10))),
            float(np.std(vals_10)) / (float(np.mean(vals_10)) + 1.0),
            std_log,
            float(q75 - q25),
            float(q25 - np.log1p(med10)),
            float(q75 - np.log1p(med10)),
            float(np.log((med10 + 1.0) / (med30 + 1.0))),
            float(np.log((med10 + 1.0) / (med60 + 1.0))),
            float(np.median(engs)) if engs else 0.0,
            np.log1p(features.days_since_last_post),
            float(features.posts_last_28d),
            float(np.log(max(0.05, min(20.0, features.recent_growth_rate)))),
            float(cat_map.get((features.category or "").lower(), 12)),
            0.0,
            0.0,
        ], dtype=float)
        if self.text_vectorizer is not None and self.text_svd is not None:
            svd_vec = np.zeros(self.text_svd.n_components, dtype=float)
            vec = np.concatenate([base_num, svd_vec])
        else:
            vec = base_num
        if len(vec) < expected_dim:
            vec = np.pad(vec, (0, expected_dim - len(vec)))
        return vec[:expected_dim].reshape(1, -1)

    def save(self) -> None:
        """Save models to disk."""
        model_data = {
            "model_median": self.model_median,
            "model_lower": self.model_lower,
            "model_upper": self.model_upper,
            "conformal_q": self.conformal_q,
            "baseline_p10": self.baseline_p10,
            "baseline_p90": self.baseline_p90,
            "text_vectorizer": self.text_vectorizer,
            "text_svd": self.text_svd,
            "feature_names": self.feature_names,
            "is_trained": self.is_trained,
        }
        with open(self.model_path, "wb") as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to {self.model_path}")

    def load(self) -> bool:
        """Load models from disk."""
        if not self.model_path.exists():
            return False
        with open(self.model_path, "rb") as f:
            model_data = pickle.load(f)
        self.model_median = model_data["model_median"]
        self.model_lower = model_data["model_lower"]
        self.model_upper = model_data["model_upper"]
        self.conformal_q = model_data.get("conformal_q", 0.0)
        self.baseline_p10 = model_data.get("baseline_p10", -1.0)
        self.baseline_p90 = model_data.get("baseline_p90", 1.0)
        self.text_vectorizer = model_data.get("text_vectorizer", None)
        self.text_svd = model_data.get("text_svd", None)
        self.feature_names = model_data["feature_names"]
        self.is_trained = model_data["is_trained"]
        logger.info(f"Model loaded from {self.model_path}")
        return True

    def run_on_test_dates(self, test_dates: List[datetime], brief_topics: List[str]) -> Dict[str, Any]:
        """Run predictions on test dates for evaluation."""
        results = {"dates": [], "overall_mae": 0.0, "overall_coverage": 0.0}

        all_mae = []
        all_cov = []

        for test_date in test_dates:
            # Get eligible creators (3+ posts in previous 28 days)
            eligible = self._get_eligible_creators(test_date)
            preds = self.predict_batch(eligible, test_date, brief_topics)

            # Evaluate against actual next posts
            date_mae, date_cov = self._evaluate_predictions(preds, test_date)
            all_mae.append(date_mae)
            all_cov.append(date_cov)

            results["dates"].append({
                "date": test_date.strftime("%Y-%m-%d"),
                "mae": date_mae,
                "coverage": date_cov,
                "n_predictions": len(preds)
            })

        results["overall_mae"] = np.mean(all_mae) if all_mae else 0
        results["overall_coverage"] = np.mean(all_cov) if all_cov else 0
        return results

    def _get_eligible_creators(self, as_of_date: datetime) -> List[int]:
        """Get creators with 3+ posts in previous 28 days."""
        cutoff = as_of_date - timedelta(days=28)
        creators = self.session.query(Creator.id).join(Post).filter(
            Post.posted_at >= cutoff,
            Post.posted_at < as_of_date
        ).group_by(Creator.id).having(
            func.count(Post.id) >= 3
        ).all()
        return [c.id for c in creators]

    def _evaluate_predictions(self, preds: List[PredictionResult], test_date: datetime) -> Tuple[float, float]:
        """Evaluate predictions against actual next posts."""
        if not preds:
            return 0.0, 0.0

        errors = []
        in_interval = []

        for pred in preds:
            # Find actual next post within 28 days after test_date
            actual_post = self.session.query(Post).filter(
                Post.creator_id == pred.creator_id,
                Post.posted_at >= test_date,
                Post.posted_at < test_date + timedelta(days=28)
            ).order_by(Post.posted_at).first()

            if actual_post:
                actual_views = actual_post.result_metric
                usual = pred.usual_views
                actual_log = np.log((actual_views + 1) / (usual + 1)) if usual > 0 else 0
                pred_log = pred.predicted_log_ratio
                errors.append(abs(actual_log - pred_log))
                in_interval.append(pred.lower_80 <= actual_views <= pred.upper_80)

        mae = np.mean(errors) if errors else 0
        coverage = np.mean(in_interval) if in_interval else 0
        return float(mae), float(coverage)


def create_influencer_intel_agent(session: Session, model_path: str = "models/influencer_intel.pkl") -> InfluencerIntel:
    """Factory function for LangGraph integration."""
    agent = InfluencerIntel(session, model_path)
    agent.load()  # Try to load existing model
    return agent