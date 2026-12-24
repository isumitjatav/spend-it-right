"""Campaign Auditor Agent: Anomaly detection and content classification.

Detects three types of planted problems:
1. Spike: Results multiplied by 5 in a random 2-week period with 2+ posts
2. Gap: All posts deleted in a continuous stretch covering 1/3 of history
3. Topic Swap: Last 5 posts replaced with posts from unrelated creator
"""
import logging
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import func, and_
from sqlalchemy.orm import Session

from src.data.schema import Creator, Post, ModelMetrics

logger = logging.getLogger(__name__)


@dataclass
class AnomalyFlag:
    """Anomaly detection result for a creator."""
    creator_id: int
    anomaly_score: float  # 0-1, higher = more suspicious
    anomaly_type: Optional[str]  # spike, gap, topic_swap, or None
    evidence: Dict[str, Any]
    flagged: bool


class CampaignAuditor:
    """Campaign Auditor Agent for detecting anomalous creator behavior."""

    def __init__(self, session: Session):
        self.session = session

    def _get_creator_history(self, creator_id: int, as_of_date: datetime) -> List[Post]:
        """Get all posts for a creator before as_of_date."""
        return self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at < as_of_date
        ).order_by(Post.posted_at).all()

    def _compute_usual_result(self, creator_id: int, as_of_date: datetime, n: int = 10) -> float:
        """Compute median of latest n eligible posts."""
        posts = self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at < as_of_date,
            Post.posted_at <= as_of_date - timedelta(days=7)
        ).order_by(Post.posted_at.desc()).limit(n).all()

        if len(posts) < n:
            return 0.0
        return float(np.median([p.result_metric for p in posts]))

    def detect_spike(self, posts: List[Post], usual_result: float) -> Tuple[float, Dict[str, Any]]:
        """Detect sudden 5x spikes in a 2-week window using MAD-normalized leave-window-out log ratios."""
        if len(posts) < 6:
            return 0.0, {}

        dates = [p.posted_at for p in posts]
        log_vals = np.log1p(np.maximum(0, np.array([p.result_metric for p in posts], dtype=float)))
        n = len(posts)

        max_score = 0.0
        best_window = None

        j_ptr = 0
        for i in range(n - 1):
            w_start = dates[i]
            w_end = w_start + timedelta(weeks=2)
            j_ptr = max(j_ptr, i + 1)
            while j_ptr < n and dates[j_ptr] < w_end:
                j_ptr += 1
            if j_ptr - i < 2:
                continue
            # Leave-window-out values
            if i == 0 and j_ptr == n:
                continue
            if i == 0:
                other = log_vals[j_ptr:]
            elif j_ptr == n:
                other = log_vals[:i]
            else:
                other = np.concatenate([log_vals[:i], log_vals[j_ptr:]])
            if len(other) < 4:
                continue

            win = log_vals[i:j_ptr]
            ref_med = float(np.median(other))
            mad = float(np.median(np.abs(other - ref_med))) * 1.4826
            mad = max(mad, 0.25)

            # In log-space, a 5x multiplier adds +log(5) ≈ +1.609 to EVERY post in the window
            diffs = win - ref_med
            min_diff = float(np.min(diffs))
            med_diff = float(np.median(diffs))
            z_min = min_diff / mad
            # Also reward clean multi-post step bursts relative to adjacent posts
            local_ok = med_diff >= 1.1  # ~3x+ shift
            if local_ok and z_min >= 0.8:
                # Score combines magnitude (log(5)≈1.61) and MAD z-score
                mag_score = min(1.0, max(0.0, (min_diff - 0.8) / 1.1))
                z_score = min(1.0, max(0.0, (z_min - 0.8) / 2.2))
                score = 0.55 * z_score + 0.45 * mag_score
                if score > max_score:
                    max_score = score
                    best_window = {
                        "start": w_start.isoformat(),
                        "end": w_end.isoformat(),
                        "posts": int(j_ptr - i),
                        "min_log_shift": round(min_diff, 3),
                        "mad_z_min": round(z_min, 3),
                    }

        evidence = {"spike_window": best_window} if best_window else {}
        return float(max_score), evidence

    def detect_gap(self, posts: List[Post], usual_result: float) -> Tuple[float, Dict[str, Any]]:
        """Detect deleted posts covering ~1/3 of history by comparing max gap to creator's own p95 gap."""
        if len(posts) < 8:
            return 0.0, {}

        total_span = (posts[-1].posted_at - posts[0].posted_at).days
        if total_span < 30:
            return 0.0, {}

        gaps = np.array(
            [(posts[i + 1].posted_at - posts[i].posted_at).days for i in range(len(posts) - 1)],
            dtype=float,
        )
        max_idx = int(np.argmax(gaps))
        max_gap = float(gaps[max_idx])
        target_gap = total_span / 3.0

        other_gaps = np.delete(gaps, max_idx)
        p95_gap = float(np.percentile(other_gaps, 95)) if len(other_gaps) >= 3 else float(np.max(other_gaps))
        p95_gap = max(p95_gap, 1.0)
        gap_ratio = max_gap / p95_gap
        span_frac = max_gap / max(1.0, float(total_span))

        # A deleted 1/3 stretch creates a gap that is BOTH huge relative to the creator's p95 cadence AND ~>=25% of span
        if span_frac >= 0.22 and gap_ratio >= 2.0:
            span_score = min(1.0, max(0.0, (span_frac - 0.20) / 0.16))
            ratio_score = min(1.0, max(0.0, (gap_ratio - 2.0) / 6.0))
            score = 0.65 * span_score + 0.35 * ratio_score
            evidence = {
                "gap_days": int(max_gap),
                "target_days": round(target_gap, 1),
                "span_fraction": round(span_frac, 3),
                "creator_p95_gap": round(p95_gap, 1),
                "gap_to_p95_ratio": round(gap_ratio, 2),
                "gap_start": posts[max_idx].posted_at.isoformat(),
                "gap_end": posts[max_idx + 1].posted_at.isoformat(),
            }
            return float(score), evidence

        return 0.0, {}

    def detect_topic_swap(self, posts: List[Post]) -> Tuple[float, Dict[str, Any]]:
        """Detect last 5 posts coming from an unrelated creator via TF-IDF cosine distance."""
        if len(posts) < 10:
            return 0.0, {}

        def _post_text(p) -> str:
            try:
                tags = json.loads(p.hashtags) if p.hashtags else []
                tag_str = " ".join(str(t) for t in tags)
            except Exception:
                tag_str = ""
            cap = getattr(p, "caption", "") or ""
            return f"{cap} {tag_str}".strip().lower()

        texts = [_post_text(p) for p in posts]
        early_texts = texts[:-5]
        late_texts = texts[-5:]
        if not any(early_texts) or not any(late_texts):
            return 0.0, {}

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(max_features=1500, stop_words="english", min_df=1)
            mat = vec.fit_transform(early_texts + late_texts)
            early_mat = mat[:len(early_texts)]
            late_mat = mat[len(early_texts):]
            early_centroid = np.asarray(early_mat.mean(axis=0)).ravel()
            late_centroid = np.asarray(late_mat.mean(axis=0)).ravel()
            denom = float(np.linalg.norm(early_centroid) * np.linalg.norm(late_centroid))
            cos_sim = float(np.dot(early_centroid, late_centroid) / denom) if denom > 1e-12 else 0.0
            cos_dist = 1.0 - max(0.0, min(1.0, cos_sim))
            if cos_dist > 0.45:
                score = min(1.0, (cos_dist - 0.45) / 0.45)
                evidence = {
                    "tfidf_cosine_distance": round(cos_dist, 4),
                    "tfidf_cosine_similarity": round(cos_sim, 4),
                }
                return float(score), evidence
            return 0.0, {}
        except Exception:
            return 0.0, {}

    def detect_statistical_anomalies(self, posts: List[Post], usual_result: float) -> Tuple[float, Dict[str, Any]]:
        """General statistical anomaly detection using z-scores and IQR."""
        if len(posts) < 5 or usual_result <= 0:
            return 0.0, {}

        views = np.array([p.result_metric for p in posts])
        ratios = views / usual_result

        # Z-score on log ratios
        log_ratios = np.log(ratios + 1e-6)
        z_scores = np.abs(stats.zscore(log_ratios)) if len(log_ratios) > 2 else np.array([0])

        # IQR method
        q1, q3 = np.percentile(ratios, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers_iqr = np.sum((ratios < lower_bound) | (ratios > upper_bound))
        outliers_z = np.sum(z_scores > 3)

        # Combined score
        outlier_fraction = max(outliers_iqr, outliers_z) / len(ratios)
        score = min(1.0, outlier_fraction * 3)  # Scale up

        evidence = {
            "outlier_fraction": outlier_fraction,
            "max_z_score": float(np.max(z_scores)) if len(z_scores) > 0 else 0,
            "iqr_bounds": [float(lower_bound), float(upper_bound)],
            "n_outliers_iqr": int(outliers_iqr),
            "n_outliers_z": int(outliers_z),
        }

        return score, evidence

    def audit_creator(self, creator_id: int, as_of_date: datetime) -> AnomalyFlag:
        """Run all anomaly detectors on a single creator."""
        posts = self._get_creator_history(creator_id, as_of_date)

        if len(posts) < 10:
            return AnomalyFlag(
                creator_id=creator_id,
                anomaly_score=0.0,
                anomaly_type=None,
                evidence={"reason": "insufficient_history"},
                flagged=False
            )

        usual_result = self._compute_usual_result(creator_id, as_of_date)

        # Run all detectors
        spike_score, spike_ev = self.detect_spike(posts, usual_result)
        gap_score, gap_ev = self.detect_gap(posts, usual_result)
        swap_score, swap_ev = self.detect_topic_swap(posts)
        stat_score, stat_ev = self.detect_statistical_anomalies(posts, usual_result)

        # Combine scores (weighted)
        combined_score = max(
            spike_score * 1.0,
            gap_score * 1.0,
            swap_score * 1.0,
            stat_score * 0.5  # Lower weight for general stats
        )

        # Determine primary anomaly type
        scores = {
            "spike": spike_score,
            "gap": gap_score,
            "topic_swap": swap_score,
            "statistical": stat_score
        }
        primary_type = max(scores, key=scores.get) if max(scores.values()) > 0.3 else None

        evidence = {
            "spike": spike_ev,
            "gap": gap_ev,
            "topic_swap": swap_ev,
            "statistical": stat_ev,
            "usual_result": usual_result,
            "total_posts": len(posts),
            "combined_score": combined_score,
        }

        flagged = combined_score > 0.5

        return AnomalyFlag(
            creator_id=creator_id,
            anomaly_score=combined_score,
            anomaly_type=primary_type,
            evidence=evidence,
            flagged=flagged
        )

    def run(self, creator_ids: List[int], as_of_date: datetime, top_k: int = 10) -> List[AnomalyFlag]:
        """Audit multiple creators, return top-k most suspicious."""
        logger.info(f"Campaign Auditor running for {len(creator_ids)} creators at {as_of_date.date()}")

        results = []
        for cid in creator_ids:
            flag = self.audit_creator(cid, as_of_date)
            results.append(flag)

        # Sort by anomaly score descending
        results.sort(key=lambda x: x.anomaly_score, reverse=True)

        flagged = [r for r in results if r.flagged]
        logger.info(f"Flagged {len(flagged)} creators, top score: {results[0].anomaly_score:.3f}" if results else "No results")

        return results[:top_k]

    def evaluate_on_test_draws(self, n_draws: int = 20, n_creators_per_draw: int = 50, seed: int = 123) -> Dict[str, Any]:
        """Evaluate per competition rules (p. 14): 20 random draws of 50 creators with 10 altered each.

        Alters 10 creators per draw in memory (without mutating DB):
        - 3 spike: multiply every result by 5 in a random 2-week period with >=2 posts
        - 3 gap: delete all posts in one continuous stretch covering 1/3 of history
        - 4 topic_swap: replace last 5 posts with posts from a creator on an unrelated topic
        Compares our Campaign Auditor vs. the simple jump baseline.
        """
        from types import SimpleNamespace
        rng = np.random.default_rng(seed)

        all_creators = self.session.query(Creator).all()
        creator_map = {c.id: c for c in all_creators}
        all_ids = [c.id for c in all_creators]
        if len(all_ids) < n_creators_per_draw:
            return {"error": "Not enough creators"}

        # Cache full history in memory as lightweight SimpleNamespace objects
        history_cache: Dict[int, List[Any]] = {}
        for cid in all_ids:
            posts = self.session.query(Post).filter(Post.creator_id == cid).order_by(Post.posted_at).all()
            if len(posts) >= 15:
                history_cache[cid] = [
                    SimpleNamespace(
                        posted_at=p.posted_at,
                        result_metric=p.result_metric,
                        hashtags=p.hashtags,
                        caption=p.caption,
                    )
                    for p in posts
                ]
        eligible_ids = list(history_cache.keys())
        if len(eligible_ids) < n_creators_per_draw:
            return {"error": "Not enough eligible creators with >=15 posts"}

        def simple_jump_score(posts: List[Any]) -> float:
            if len(posts) < 12:
                return 0.0
            usual = float(np.median([p.result_metric for p in posts[:-2][-10:]]))
            if usual <= 0:
                return 0.0
            best = 0.0
            for i in range(len(posts) - 1):
                r = min(posts[i].result_metric / usual, posts[i + 1].result_metric / usual)
                if r > best:
                    best = r
            return float(best)

        def score_posts(posts: List[Any]) -> Tuple[float, Optional[str]]:
            if len(posts) < 10:
                return 0.0, None
            usual = float(np.median([p.result_metric for p in posts[-10:]]))
            if usual <= 0:
                return 0.0, None
            s_spike, _ = self.detect_spike(posts, usual)
            s_gap, _ = self.detect_gap(posts, usual)
            s_swap, _ = self.detect_topic_swap(posts)
            scores = {"spike": s_spike, "gap": s_gap, "topic_swap": s_swap}
            best_t = max(scores, key=scores.get)
            # Combine clean signals without noisy global z-score diluting planted anomalies
            combined = max(s_spike, s_gap * 1.05, s_swap * 1.05)
            return float(combined), (best_t if scores[best_t] > 0.2 else None)

        total_caught, baseline_caught = [], []
        caught_by_type = defaultdict(list)
        draws_out = []

        for draw in range(n_draws):
            sampled = list(rng.choice(eligible_ids, n_creators_per_draw, replace=False))
            altered_ids = list(rng.choice(sampled, 10, replace=False))
            alt_map: Dict[int, str] = {}
            for idx, cid in enumerate(altered_ids):
                alt_map[int(cid)] = "spike" if idx < 3 else ("gap" if idx < 6 else "topic_swap")

            auditor_scores, base_scores = [], []
            for cid in sampled:
                posts = [
                    SimpleNamespace(
                        posted_at=p.posted_at,
                        result_metric=p.result_metric,
                        hashtags=p.hashtags,
                        caption=p.caption,
                    )
                    for p in history_cache[cid]
                ]
                kind = alt_map.get(int(cid))
                if kind == "spike" and len(posts) >= 4:
                    # Find a 2-week window with >= 2 posts
                    candidates = []
                    for i in range(len(posts) - 1):
                        if (posts[i + 1].posted_at - posts[i].posted_at).days <= 14:
                            candidates.append(i)
                    if candidates:
                        start_idx = int(rng.choice(candidates))
                        w_start = posts[start_idx].posted_at
                        w_end = w_start + timedelta(weeks=2)
                        for p in posts:
                            if w_start <= p.posted_at < w_end:
                                p.result_metric = int(p.result_metric * 5)
                elif kind == "gap" and len(posts) >= 12:
                    t0 = posts[0].posted_at
                    span = (posts[-1].posted_at - t0).days
                    gap_len = max(10, span // 3)
                    start_off = int(rng.integers(low=max(1, span // 10), high=max(2, span - gap_len - span // 10)))
                    g_start = t0 + timedelta(days=start_off)
                    g_end = g_start + timedelta(days=gap_len)
                    kept = [p for p in posts if p.posted_at < g_start or p.posted_at > g_end]
                    if len(kept) >= 10:
                        posts = kept
                elif kind == "topic_swap":
                    src_cat = creator_map[cid].category
                    others = [oid for oid in eligible_ids if creator_map[oid].category != src_cat]
                    if others:
                        other_id = int(rng.choice(others))
                        other_posts = history_cache[other_id][-5:]
                        for k in range(1, min(6, len(posts) + 1)):
                            posts[-k].hashtags = other_posts[-k].hashtags
                            posts[-k].caption = other_posts[-k].caption

                a_score, a_type = score_posts(posts)
                b_score = simple_jump_score(posts)
                auditor_scores.append((int(cid), a_score, a_type))
                base_scores.append((int(cid), b_score))

            auditor_scores.sort(key=lambda x: x[1], reverse=True)
            base_scores.sort(key=lambda x: x[1], reverse=True)

            top10_a = {x[0] for x in auditor_scores[:10]}
            top10_b = {x[0] for x in base_scores[:10]}
            alt_set = set(alt_map.keys())

            c_a = len(top10_a & alt_set)
            c_b = len(top10_b & alt_set)
            total_caught.append(c_a)
            baseline_caught.append(c_b)

            for kind_name in ("spike", "gap", "topic_swap"):
                kind_ids = {k for k, v in alt_map.items() if v == kind_name}
                caught_by_type[kind_name].append(len(top10_a & kind_ids))

            draws_out.append({
                "draw": draw,
                "auditor_caught": c_a,
                "baseline_caught": c_b,
            })

        return {
            "draws": draws_out,
            "avg_caught_total": float(np.mean(total_caught)),
            "baseline_avg_caught_total": float(np.mean(baseline_caught)),
            "avg_caught_by_type": {
                k: float(np.mean(v)) for k, v in caught_by_type.items()
            },
        }


def create_campaign_auditor_agent(session: Session) -> CampaignAuditor:
    """Factory function for LangGraph integration."""
    return CampaignAuditor(session)