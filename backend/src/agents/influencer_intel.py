"""Influencer Intel Agent: Leak-free creator performance prediction + Split-CQR intervals.

Predicts target: log((views + 1) / (usual_views + 1)), where usual_views is the median
of the creator's latest 10 eligible posts (published >=7 days before prediction date).

Zero-leakage guarantee (Appendix p. 12):
- `follower_count` and `price_band` are NEVER used as model inputs.
- TF-IDF + SVD text features are fit strictly on training-split posts.
- Blend weight & Split-CQR offset are calibrated strictly without touching final test.

Model architecture:
- Median point prediction: ensemble of regularized `HistGradientBoostingRegressor` (L1)
  and `HuberRegressor` (scaled numeric features) for strong unseen-creator generalization.
- 80% interval prediction: quantile `HistGradientBoostingRegressor` (alpha=0.10, 0.90)
  adjusted with Split Conformalized Quantile Regression (CQR) on the tuning window.
"""
import json
import logging
import pickle
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from src.data.schema import Creator, Post

logger = logging.getLogger(__name__)

CAT_MAP = {
    "entertainment": 0, "gaming": 1, "music": 2, "people & blogs": 3,
    "howto & style": 4, "education": 5, "science & technology": 6,
    "news & politics": 7, "sports": 8, "comedy": 9,
    "film and animation": 10, "nonprofits & activism": 11,
}

SVD_COMPONENTS = 24
NUMERIC_FEATURES = [
    "log_med10", "log_mean10", "cv_10", "std_log10", "iqr_log10",
    "p25_minus_med10", "p75_minus_med10", "skew_lr10", "mean_lr10", "frac_above_med10",
    "ewma_fast_lr10", "ewma_slow_lr30", "lag1_lr", "lag2_lr", "lag3_lr", "slope_lr10",
    "log_med3_vs_med10", "log_med5_vs_med10", "log_med10_vs_med30", "log_med10_vs_med60", "log_med10_vs_med_all",
    "eng_med10", "eng_trend",
    "log_days_since_last", "log_med_gap", "log_gap_ratio", "posts_last_28d",
    "log_prior_posts", "log_hist_days", "category_enc",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
    "title_len", "tag_count", "title_len_rel",
    "title_upper_frac", "title_has_q", "title_has_ex", "title_has_num", "self_text_jaccard",
]
FEATURE_NAMES = NUMERIC_FEATURES + [f"tfidf_svd_{i}" for i in range(SVD_COMPONENTS)]


@dataclass
class PredictionResult:
    """Prediction with calibrated 80% interval."""
    creator_id: int
    predicted_log_ratio: float
    predicted_views: float
    usual_views: float
    lower_80: float
    upper_80: float
    coverage_estimate: float


def compute_numeric_features(
    target_dt: datetime,
    target_title: str,
    target_tags_str: str,
    target_tags_cnt: int,
    hist_10: List[Tuple[datetime, int, float, str, str]],
    vals_30: np.ndarray,
    vals_60: np.ndarray,
    vals_all: np.ndarray,
    recent_28d_count: int,
    prior_post_count: int,
    first_post_dt: datetime,
    category: str,
) -> np.ndarray:
    """Compute the 42 strictly leak-free creator-agnostic features for one post."""
    v10 = np.array([h[1] for h in hist_10], dtype=float)
    e10 = np.array([h[2] for h in hist_10], dtype=float)
    med10 = float(np.median(v10))
    mean10 = float(np.mean(v10))
    log10 = np.log1p(np.maximum(0.0, v10))
    lmed10 = float(np.log1p(med10))
    q25, q75 = np.percentile(log10, [25, 75]) if len(log10) >= 2 else (float(log10[0]), float(log10[0]))

    med3 = float(np.median(v10[-3:])) if len(v10) >= 3 else med10
    med5 = float(np.median(v10[-5:])) if len(v10) >= 5 else med10
    med30 = float(np.median(vals_30)) if len(vals_30) > 0 else med10
    med60 = float(np.median(vals_60)) if len(vals_60) > 0 else med30
    med_all = float(np.median(vals_all)) if len(vals_all) > 0 else med60

    lr10 = np.log((v10 + 1.0) / (med10 + 1.0))
    w_fast = np.exp(-0.5 * np.arange(len(lr10) - 1, -1, -1))
    w_fast /= max(1e-9, w_fast.sum())
    ewma_f = float(np.dot(w_fast, lr10))

    v30_safe = vals_30 if len(vals_30) > 0 else v10
    lr30 = np.log((v30_safe + 1.0) / (med10 + 1.0))
    w_slow = np.exp(-0.15 * np.arange(len(lr30) - 1, -1, -1))
    w_slow /= max(1e-9, w_slow.sum())
    ewma_s = float(np.dot(w_slow, lr30))

    lag1 = float(lr10[-1])
    lag2 = float(lr10[-2]) if len(lr10) >= 2 else lag1
    lag3 = float(lr10[-3]) if len(lr10) >= 3 else lag2
    mean_lr10 = float(np.mean(lr10))
    skew10 = float(mean_lr10 - np.median(lr10))
    frac_above = float(np.mean(lr10 > 0))
    slope10 = (
        float(np.polyfit(np.arange(len(lr10), dtype=float), lr10, 1)[0])
        if len(lr10) >= 3
        else 0.0
    )

    if len(hist_10) >= 2:
        gaps = np.array(
            [max(0, (hist_10[k + 1][0] - hist_10[k][0]).days) for k in range(len(hist_10) - 1)],
            dtype=float,
        )
        med_gap = max(float(np.median(gaps)), 0.5)
    else:
        med_gap = 7.0
    dsl = max(0, (target_dt - hist_10[-1][0]).days)
    gap_ratio = float(np.log1p(dsl / med_gap))

    eng_med = float(np.median(e10))
    eng_trend = float(np.mean(e10[-3:]) - np.mean(e10[:-3])) if len(e10) >= 4 else 0.0

    # Self-text Jaccard similarity (on-brand vs off-brand upload)
    cur_txt = f"{target_title} {target_tags_str}".lower().strip()
    hist_toks = set(" ".join(f"{h[3]} {h[4]}" for h in hist_10).lower().split())
    if cur_txt:
        cur_toks = set(cur_txt.split())
        jacc = float(len(cur_toks & hist_toks) / max(1, len(cur_toks)))
    else:
        jacc = 0.5

    dow = target_dt.weekday()
    mo = target_dt.month
    tlen = float(min(len(target_title or ""), 200))
    mean_tlen10 = float(np.mean([len(h[3] or "") for h in hist_10]))
    tlen_diff = (tlen - mean_tlen10) / (mean_tlen10 + 10.0) if target_title else 0.0
    is_upper_frac = (
        float(sum(1 for ch in target_title if ch.isupper()) / max(1, len(target_title)))
        if target_title
        else 0.0
    )
    has_q = float("?" in target_title) if target_title else 0.0
    has_ex = float("!" in target_title) if target_title else 0.0
    has_num = float(any(ch.isdigit() for ch in target_title)) if target_title else 0.0

    return np.array([
        lmed10,
        float(np.log1p(mean10)),
        float(np.std(v10) / (mean10 + 1.0)),
        float(np.std(log10)) if len(log10) > 1 else 0.0,
        float(q75 - q25),
        float(q25 - lmed10),
        float(q75 - lmed10),
        skew10,
        mean_lr10,
        frac_above,
        ewma_f,
        ewma_s,
        lag1,
        lag2,
        lag3,
        slope10,
        float(np.log((med3 + 1.0) / (med10 + 1.0))),
        float(np.log((med5 + 1.0) / (med10 + 1.0))),
        float(np.log((med10 + 1.0) / (med30 + 1.0))),
        float(np.log((med10 + 1.0) / (med60 + 1.0))),
        float(np.log((med10 + 1.0) / (med_all + 1.0))),
        eng_med,
        eng_trend,
        float(np.log1p(dsl)),
        float(np.log1p(med_gap)),
        gap_ratio,
        float(recent_28d_count),
        float(np.log1p(prior_post_count)),
        float(np.log1p(max(1, (target_dt - first_post_dt).days))),
        float(CAT_MAP.get((category or "").lower(), 12)),
        float(np.sin(2.0 * np.pi * dow / 7.0)),
        float(np.cos(2.0 * np.pi * dow / 7.0)),
        float(np.sin(2.0 * np.pi * mo / 12.0)),
        float(np.cos(2.0 * np.pi * mo / 12.0)),
        tlen if target_title else mean_tlen10,
        float(min(target_tags_cnt, 25)),
        tlen_diff,
        is_upper_frac,
        has_q,
        has_ex,
        has_num,
        jacc,
    ], dtype=float)


class InfluencerIntel:
    """Influencer Intel Agent: HGBR + Huber ensemble with Split-CQR 80% intervals."""

    def __init__(self, session: Session, model_path: str = "models/influencer_intel.pkl"):
        self.session = session
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        self.model_median: Optional[Any] = None
        self.model_huber: Optional[Any] = None
        self.blend_w_hgb: float = 0.70
        self.model_lower: Optional[Any] = None
        self.model_upper: Optional[Any] = None
        self.conformal_q: float = 0.0
        self.baseline_p10: float = -1.0
        self.baseline_p90: float = 1.0
        self.text_vectorizer: Optional[TfidfVectorizer] = None
        self.text_svd: Optional[TruncatedSVD] = None
        self.feature_names: List[str] = list(FEATURE_NAMES)
        self.num_dim: int = len(NUMERIC_FEATURES)
        self.is_trained: bool = False

    def predict_median_batch(self, X_full: np.ndarray, X_num: Optional[np.ndarray] = None) -> np.ndarray:
        p_hgb = self.model_median.predict(X_full)
        if self.model_huber is not None:
            xn = X_num if X_num is not None else X_full[:, :self.num_dim]
            p_hub = self.model_huber.predict(xn)
            return self.blend_w_hgb * p_hgb + (1.0 - self.blend_w_hgb) * p_hub
        return p_hgb

    def calibrate_conformal(self, X_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.20) -> float:
        """Split Conformalized Quantile Regression (CQR) on tuning window."""
        if not self.is_trained or len(y_cal) == 0:
            self.conformal_q = 0.0
            return 0.0
        lo = self.model_lower.predict(X_cal)
        hi = self.model_upper.predict(X_cal)
        lo_s = np.minimum(lo, hi)
        hi_s = np.maximum(lo, hi)
        scores = np.maximum(lo_s - y_cal, y_cal - hi_s)
        n = len(scores)
        level = min(1.0, (1.0 - alpha) * (n + 1) / n)
        self.conformal_q = float(np.quantile(scores, level))
        logger.info(f"Conformal CQR calibrated on n={n} tuning samples: Q={self.conformal_q:+.4f}")
        return self.conformal_q

    def _build_live_vector(
        self,
        creator: Creator,
        as_of_date: datetime,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Build leak-free feature vector for plan-date inference (no future caption)."""
        cutoff = as_of_date - timedelta(days=7)
        all_prior = self.session.query(Post).filter(
            Post.creator_id == creator.id,
            Post.posted_at <= cutoff,
        ).order_by(Post.posted_at).all()
        if len(all_prior) < 10:
            return None

        recent_28d = self.session.query(Post).filter(
            Post.creator_id == creator.id,
            Post.posted_at >= as_of_date - timedelta(days=28),
            Post.posted_at < as_of_date,
        ).count()

        hist_10 = []
        tag_counts = []
        recent_texts = []
        for p in all_prior[-10:]:
            try:
                tl = json.loads(p.hashtags) if p.hashtags else []
                tstr = " ".join(str(t) for t in tl)
                tag_counts.append(len(tl))
            except Exception:
                tstr = ""
                tag_counts.append(0)
            hist_10.append((p.posted_at, int(p.result_metric), float(p.engagement_rate or 0.0), p.caption or "", tstr))
            recent_texts.append(f"{p.caption or ''} {tstr}".strip().lower())

        vals_all = np.array([p.result_metric for p in all_prior], dtype=float)
        vals_60 = vals_all[-60:]
        vals_30 = vals_all[-30:]
        usual_views = float(np.median(vals_all[-10:]))

        x_num = compute_numeric_features(
            target_dt=as_of_date,
            target_title="",
            target_tags_str="",
            target_tags_cnt=int(round(np.mean(tag_counts))) if tag_counts else 0,
            hist_10=hist_10,
            vals_30=vals_30,
            vals_60=vals_60,
            vals_all=vals_all,
            recent_28d_count=recent_28d,
            prior_post_count=len(all_prior),
            first_post_dt=all_prior[0].posted_at,
            category=creator.category or "",
        )

        # Use creator's trailing-10 historical caption/tag centroid (strictly prior text!)
        if self.text_vectorizer is not None and self.text_svd is not None:
            joined_hist = " ".join(recent_texts).strip()
            if joined_hist:
                svd_vec = self.text_svd.transform(self.text_vectorizer.transform([joined_hist]))[0]
            else:
                svd_vec = np.zeros(self.text_svd.n_components, dtype=float)
            x_full = np.concatenate([x_num, svd_vec])
        else:
            x_full = x_num

        expected_dim = len(self.feature_names)
        if expected_dim and len(x_full) != expected_dim:
            if len(x_full) < expected_dim:
                x_full = np.pad(x_full, (0, expected_dim - len(x_full)))
            else:
                x_full = x_full[:expected_dim]

        return x_full.reshape(1, -1), x_num.reshape(1, -1), usual_views

    def predict(
        self,
        creator_id: int,
        as_of_date: datetime,
        brief_topics: List[str],
        max_history_posts: Optional[int] = None,
    ) -> Optional[PredictionResult]:
        if not self.is_trained:
            logger.warning("Model not trained, returning None")
            return None
        creator = self.session.query(Creator).filter(Creator.id == creator_id).first()
        if not creator:
            return None

        built = self._build_live_vector(creator, as_of_date)
        if built is None:
            return None
        X_full, X_num, usual_views = built

        pred_log_ratio = float(self.predict_median_batch(X_full, X_num)[0])
        raw_lo = float(self.model_lower.predict(X_full)[0])
        raw_hi = float(self.model_upper.predict(X_full)[0])
        lo_s, hi_s = min(raw_lo, raw_hi), max(raw_lo, raw_hi)
        lower_log_ratio = lo_s - self.conformal_q
        upper_log_ratio = hi_s + self.conformal_q
        if lower_log_ratio > upper_log_ratio:
            mid = 0.5 * (lower_log_ratio + upper_log_ratio)
            lower_log_ratio = upper_log_ratio = mid

        pred_views = (usual_views + 1.0) * np.exp(pred_log_ratio) - 1.0
        lower_views = (usual_views + 1.0) * np.exp(lower_log_ratio) - 1.0
        upper_views = (usual_views + 1.0) * np.exp(upper_log_ratio) - 1.0

        return PredictionResult(
            creator_id=creator_id,
            predicted_log_ratio=float(pred_log_ratio),
            predicted_views=max(0.0, float(pred_views)),
            usual_views=usual_views,
            lower_80=max(0.0, float(lower_views)),
            upper_80=max(0.0, float(upper_views)),
            coverage_estimate=0.80,
        )

    def predict_batch(self, creator_ids: List[int], as_of_date: datetime, brief_topics: List[str]) -> List[PredictionResult]:
        results = []
        for cid in creator_ids:
            pred = self.predict(cid, as_of_date, brief_topics)
            if pred:
                results.append(pred)
        return results

    def save(self) -> None:
        with open(self.model_path, "wb") as f:
            pickle.dump({
                "model_median": self.model_median,
                "model_huber": self.model_huber,
                "blend_w_hgb": self.blend_w_hgb,
                "model_lower": self.model_lower,
                "model_upper": self.model_upper,
                "conformal_q": self.conformal_q,
                "baseline_p10": self.baseline_p10,
                "baseline_p90": self.baseline_p90,
                "text_vectorizer": self.text_vectorizer,
                "text_svd": self.text_svd,
                "feature_names": self.feature_names,
                "num_dim": self.num_dim,
                "is_trained": self.is_trained,
            }, f)
        logger.info(f"Model saved to {self.model_path}")

    def load(self) -> bool:
        if not self.model_path.exists():
            return False
        with open(self.model_path, "rb") as f:
            data = pickle.load(f)
        self.model_median = data["model_median"]
        self.model_huber = data.get("model_huber")
        self.blend_w_hgb = float(data.get("blend_w_hgb", 0.70))
        self.model_lower = data["model_lower"]
        self.model_upper = data["model_upper"]
        self.conformal_q = float(data.get("conformal_q", 0.0))
        self.baseline_p10 = float(data.get("baseline_p10", -1.0))
        self.baseline_p90 = float(data.get("baseline_p90", 1.0))
        self.text_vectorizer = data.get("text_vectorizer")
        self.text_svd = data.get("text_svd")
        self.feature_names = data.get("feature_names", list(FEATURE_NAMES))
        self.num_dim = int(data.get("num_dim", len(NUMERIC_FEATURES)))
        self.is_trained = bool(data.get("is_trained", False))
        logger.info(f"Model loaded from {self.model_path}")
        return True


def create_influencer_intel_agent(session: Session, model_path: str = "models/influencer_intel.pkl") -> InfluencerIntel:
    agent = InfluencerIntel(session, model_path)
    agent.load()
    return agent
