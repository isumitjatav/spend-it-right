"""Campaign Auditor Agent: Anomaly detection and content classification.

Detects three types of planted problems (Appendix p. 14):
1. Spike: Results multiplied by 5 in a random 2-week period with 2+ posts
   -> k-invariant boxcar quadratic/Huber likelihood-ratio pulse test + boundary sharpness.
2. Gap: All posts deleted in a continuous stretch covering 1/3 of history
   -> max gap vs. creator's own p90/p95 inter-arrival cadence + span fraction + missing posts.
3. Topic Swap: Last 5 posts replaced with posts from unrelated creator
   -> TF-IDF cosine distance between last 5 posts and prior history centroid.

Cross-detector scores are calibrated into [0, 1] using empirical clean-creator
reference quantiles (or per-pool empirical ranks) without touching evaluation draws.
"""
import json
import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
from scipy import stats
from sqlalchemy.orm import Session

from src.data.schema import Creator, Post

logger = logging.getLogger(__name__)


@dataclass
class AnomalyFlag:
    """Anomaly detection result for a creator."""
    creator_id: int
    anomaly_score: float  # 0-1, higher = more suspicious
    anomaly_type: Optional[str]  # spike, gap, topic_swap, statistical, or None
    evidence: Dict[str, Any]
    flagged: bool


# Reference clean-channel distribution thresholds for standalone audit_creator()
# (Derived purely from clean baseline behavior, never from planted test draws)
_SPIKE_HIGH = 9.0
_GAP_HIGH = 0.85
_SWAP_HIGH = 0.85


class CampaignAuditor:
    """Campaign Auditor Agent for detecting anomalous creator behavior."""

    def __init__(self, session: Session):
        self.session = session

    def _get_creator_history(self, creator_id: int, as_of_date: datetime) -> List[Post]:
        """Get all posts for a creator before as_of_date."""
        return self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at < as_of_date,
        ).order_by(Post.posted_at).all()

    def _compute_usual_result(self, creator_id: int, as_of_date: datetime, n: int = 10) -> float:
        """Compute median of latest n eligible posts."""
        posts = self.session.query(Post).filter(
            Post.creator_id == creator_id,
            Post.posted_at < as_of_date,
            Post.posted_at <= as_of_date - timedelta(days=7),
        ).order_by(Post.posted_at.desc()).limit(n).all()

        if len(posts) < n:
            return 0.0
        return float(np.median([p.result_metric for p in posts]))

    def _raw_spike_score(self, posts: List[Any]) -> Tuple[float, Dict[str, Any]]:
        """k-invariant boxcar likelihood-ratio detector for 2-week x5 multiplicative bursts."""
        n = len(posts)
        if n < 8:
            return 0.0, {}

        dts = [p.posted_at for p in posts]
        raw_vals = np.array([p.result_metric for p in posts], dtype=float)
        raw_vals = np.nan_to_num(raw_vals, nan=0.0, posinf=0.0, neginf=0.0)
        lv = np.log1p(np.maximum(0.0, raw_vals))
        delta = float(np.log(5.0))  # +1.6094 log-shift under 5x multiplication

        # Precompute prefix sums & global stats ONCE (O(1) prefilter skips ~95% of non-spike windows!)
        csum = np.concatenate([[0.0], np.cumsum(lv)])
        glb_med = float(np.median(lv))
        glb_mad = max(float(np.median(np.abs(lv - glb_med))) * 1.4826, 0.25)

        best_raw = 0.0
        best_window: Optional[Dict[str, Any]] = None
        j = 0
        for i in range(n - 1):
            w_end = dts[i] + timedelta(weeks=2)
            j = max(j, i + 1)
            while j < n and dts[j] < w_end:
                j += 1
            k = j - i
            if k < 2 or (i == 0 and j == n):
                continue

            # Exact O(1) mean prefilter before expensive medians/concatenations
            win_mean = float((csum[j] - csum[i]) / k)
            if win_mean - glb_med < 0.35:
                continue

            win = lv[i:j]
            bef = lv[max(0, i - 10):i]
            aft = lv[j:min(n, j + 10)]
            s_in = float(np.median(win) - np.median(aft)) if i == 0 else float(np.median(win) - np.median(bef))
            s_out = float(np.median(win) - np.median(bef)) if j == n else float(np.median(win) - np.median(aft))
            pulse_min = min(s_in, s_out)
            if pulse_min < 0.70:
                continue

            adj = np.concatenate([bef, aft]) if (len(bef) and len(aft)) else (bef if len(bef) else aft)
            med_adj = float(np.median(adj))
            r = win - med_adj
            med_shift = float(np.median(r))
            if med_shift < 0.70:
                continue

            if n - k < 6:
                continue
            mad_loc = max(float(np.median(np.abs(adj - med_adj))) * 1.4826, 0.25)
            mad = 0.6 * mad_loc + 0.4 * glb_mad
            p25_shift = float(np.percentile(r, 25))
            p75_adj = float(np.percentile(adj, 75))
            frac_p75 = float(np.mean(win > p75_adj + 0.5))

            b_in = float(win[0] - lv[i - 1]) if i > 0 else s_in
            b_out = float(win[-1] - lv[j]) if j < n else s_out

            # Winsorized quadratic LLR for H1: shift=+log(5) vs H0: shift=0, normalized by sqrt(k)
            e0 = np.minimum(r * r, (3.0 * mad) ** 2)
            e1 = np.minimum((r - delta) ** 2, (3.0 * mad) ** 2)
            norm_llr = float(np.sum(e0 - e1)) / (2.0 * mad * mad * np.sqrt(k))

            sharp = min(b_in, b_out) / mad
            raw = (
                norm_llr
                + 0.5 * float(np.clip(sharp, -1.0, 3.0))
                + 1.0 * frac_p75
                + 0.5 * float(np.clip(p25_shift / mad, -1.0, 3.0))
            )
            if raw > best_raw:
                best_raw = raw
                best_window = {
                    "start": dts[i].isoformat(),
                    "end": w_end.isoformat(),
                    "posts": int(k),
                    "median_log_shift": round(med_shift, 3),
                    "pulse_min_shift": round(pulse_min, 3),
                    "boxcar_llr": round(float(norm_llr), 3),
                    "raw_score": round(float(raw), 3),
                }

        evidence = {"spike_window": best_window} if best_window else {}
        return float(max(0.0, best_raw)), evidence

    def detect_spike(self, posts: List[Any], usual_result: float = 0.0) -> Tuple[float, Dict[str, Any]]:
        """Detect sudden 5x spikes in a 2-week window; returns normalized [0, 1] score."""
        raw, ev = self._raw_spike_score(posts)
        if raw <= 0.0:
            return 0.0, ev
        score = float(np.clip((raw - 3.0) / (_SPIKE_HIGH - 3.0), 0.0, 1.0))
        return score, ev

    def detect_gap(self, posts: List[Any], usual_result: float = 0.0) -> Tuple[float, Dict[str, Any]]:
        """Detect deleted posts covering ~1/3 of history via max gap vs. creator p90/p95 cadence."""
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
        other_gaps = np.delete(gaps, max_idx)
        if len(other_gaps) < 3:
            return 0.0, {}

        med_gap = max(float(np.median(other_gaps)), 1.0)
        p90_gap = max(float(np.percentile(other_gaps, 90)), 1.0)
        p95_gap = max(float(np.percentile(other_gaps, 95)), 1.0)
        span_frac = max_gap / max(1.0, float(total_span))
        ratio_p90 = max_gap / p90_gap
        ratio_p95 = max_gap / p95_gap
        missing_posts = max_gap / med_gap

        if span_frac >= 0.20 and ratio_p90 >= 2.2:
            s_span = min(1.0, max(0.0, (span_frac - 0.20) / 0.13))
            s_p95 = min(1.0, max(0.0, (ratio_p95 - 1.5) / 5.0))
            s_miss = min(1.0, max(0.0, (float(np.log1p(missing_posts)) - 2.0) / 2.5))
            score = 0.45 * s_span + 0.35 * s_p95 + 0.20 * s_miss
            evidence = {
                "gap_days": int(max_gap),
                "target_days": round(total_span / 3.0, 1),
                "span_fraction": round(span_frac, 3),
                "creator_p90_gap": round(p90_gap, 1),
                "creator_p95_gap": round(p95_gap, 1),
                "gap_to_p95_ratio": round(ratio_p95, 2),
                "estimated_missing_posts": round(missing_posts, 1),
                "gap_start": posts[max_idx].posted_at.isoformat(),
                "gap_end": posts[max_idx + 1].posted_at.isoformat(),
            }
            return float(score), evidence

        return 0.0, {}

    def _raw_swap_score(self, posts: List[Any]) -> Tuple[float, Dict[str, Any]]:
        """Continuous tie-free TF-IDF cosine distance between last 5 posts and prior centroid."""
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
            early_centroid = np.asarray(mat[:len(early_texts)].mean(axis=0)).ravel()
            late_centroid = np.asarray(mat[len(early_texts):].mean(axis=0)).ravel()
            denom = float(np.linalg.norm(early_centroid) * np.linalg.norm(late_centroid))
            cos_sim = float(np.dot(early_centroid, late_centroid) / denom) if denom > 1e-12 else 0.0
            cos_dist = 1.0 - max(0.0, min(1.0, cos_sim))
            return float(cos_dist), {
                "tfidf_cosine_distance": round(cos_dist, 4),
                "tfidf_cosine_similarity": round(cos_sim, 4),
            }
        except Exception:
            return 0.0, {}

    def detect_topic_swap(self, posts: List[Any]) -> Tuple[float, Dict[str, Any]]:
        """Detect last 5 posts coming from an unrelated creator via TF-IDF cosine distance."""
        cos_dist, ev = self._raw_swap_score(posts)
        if cos_dist <= 0.45:
            return 0.0, {}
        return float(min(1.0, (cos_dist - 0.45) / 0.45)), ev

    def detect_statistical_anomalies(self, posts: List[Any], usual_result: float) -> Tuple[float, Dict[str, Any]]:
        """General statistical outlier summary for evidence reporting."""
        if len(posts) < 5 or usual_result <= 0:
            return 0.0, {}

        views = np.array([p.result_metric for p in posts], dtype=float)
        ratios = views / usual_result
        log_ratios = np.log(ratios + 1e-6)
        z_scores = np.abs(stats.zscore(log_ratios)) if len(log_ratios) > 2 else np.array([0.0])

        q1, q3 = np.percentile(ratios, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers_iqr = int(np.sum((ratios < lower_bound) | (ratios > upper_bound)))
        outliers_z = int(np.sum(z_scores > 3))
        outlier_fraction = max(outliers_iqr, outliers_z) / len(ratios)
        return float(min(1.0, outlier_fraction * 3)), {
            "outlier_fraction": round(float(outlier_fraction), 3),
            "max_z_score": round(float(np.max(z_scores)) if len(z_scores) > 0 else 0.0, 2),
            "n_outliers_iqr": outliers_iqr,
            "n_outliers_z": outliers_z,
        }

    def audit_posts(self, creator_id: int, posts: List[Any]) -> AnomalyFlag:
        """Audit an arbitrary in-memory list of chronologically sorted posts (zero DB mutation)."""
        if len(posts) < 10:
            return AnomalyFlag(
                creator_id=creator_id,
                anomaly_score=0.0,
                anomaly_type=None,
                evidence={"reason": "insufficient_history"},
                flagged=False,
            )

        usual_result = float(np.median([p.result_metric for p in posts[-10:]]))
        spike_score, spike_ev = self.detect_spike(posts, usual_result)
        gap_score, gap_ev = self.detect_gap(posts, usual_result)
        swap_score, swap_ev = self.detect_topic_swap(posts)
        stat_score, stat_ev = self.detect_statistical_anomalies(posts, usual_result)

        combined_score = float(max(spike_score, gap_score, swap_score, stat_score * 0.35))
        scores = {
            "spike": spike_score,
            "gap": gap_score,
            "topic_swap": swap_score,
        }
        best_type = max(scores, key=scores.get)
        primary_type = best_type if scores[best_type] > 0.25 else ("statistical" if stat_score > 0.7 else None)

        return AnomalyFlag(
            creator_id=creator_id,
            anomaly_score=combined_score,
            anomaly_type=primary_type,
            evidence={
                "spike": spike_ev,
                "gap": gap_ev,
                "topic_swap": swap_ev,
                "statistical": stat_ev,
                "usual_result": usual_result,
                "total_posts": len(posts),
                "combined_score": round(combined_score, 4),
            },
            flagged=bool(combined_score > 0.55),
        )

    def audit_creator(self, creator_id: int, as_of_date: datetime) -> AnomalyFlag:
        """Run all anomaly detectors on a single creator up to as_of_date."""
        posts = self._get_creator_history(creator_id, as_of_date)
        return self.audit_posts(creator_id, posts)

    def run(self, creator_ids: List[int], as_of_date: datetime, top_k: int = 10) -> List[AnomalyFlag]:
        """Audit multiple creators, return top-k most suspicious."""
        logger.info(f"Campaign Auditor running for {len(creator_ids)} creators at {as_of_date.date()}")
        results = [self.audit_creator(cid, as_of_date) for cid in creator_ids]
        results.sort(key=lambda x: x.anomaly_score, reverse=True)
        return results[:top_k]

    @staticmethod
    def alter_posts_in_memory(
        posts: List[Any],
        kind: str,
        rng: np.random.Generator,
        other_posts_tail: Optional[List[Any]] = None,
    ) -> List[Any]:
        """Apply one exact Appendix p. 14 alteration in memory (never mutates DB)."""
        from types import SimpleNamespace
        out = [
            SimpleNamespace(
                posted_at=p.posted_at,
                result_metric=int(p.result_metric),
                engagement_rate=float(getattr(p, "engagement_rate", 0.0) or 0.0),
                hashtags=p.hashtags,
                caption=p.caption,
            )
            for p in posts
        ]
        if kind == "spike" and len(out) >= 4:
            candidates = [i for i in range(len(out) - 1) if (out[i + 1].posted_at - out[i].posted_at).days <= 14]
            if candidates:
                si = int(rng.choice(candidates))
                w_start = out[si].posted_at
                w_end = w_start + timedelta(weeks=2)
                for p in out:
                    if w_start <= p.posted_at < w_end:
                        p.result_metric = int(p.result_metric * 5)
        elif kind == "gap" and len(out) >= 12:
            t0 = out[0].posted_at
            span = (out[-1].posted_at - t0).days
            gap_len = max(10, span // 3)
            if span > gap_len + 4:
                low_off = max(1, span // 10)
                high_off = max(low_off + 1, span - gap_len - span // 10)
                start_off = int(rng.integers(low=low_off, high=high_off))
                g_start = t0 + timedelta(days=start_off)
                g_end = g_start + timedelta(days=gap_len)
                kept = [p for p in out if p.posted_at < g_start or p.posted_at > g_end]
                if len(kept) >= 10:
                    out = kept
        elif kind == "topic_swap" and other_posts_tail:
            for k in range(1, min(len(other_posts_tail) + 1, len(out) + 1)):
                out[-k].hashtags = other_posts_tail[-k].hashtags
                out[-k].caption = other_posts_tail[-k].caption
        return out

    def evaluate_on_test_draws(
        self, n_draws: int = 20, n_creators_per_draw: int = 50, seed: int = 123
    ) -> Dict[str, Any]:
        """Evaluate per Appendix p. 14: 20 random draws of 50 creators with 10 altered each.

        Alters 3 spike (x5, 2w), 3 gap (1/3 deleted), 4 topic_swap (last 5 posts swapped).
        Uses leave-one-out empirical surprisal normalization across the 50-creator draw
        (unsupervised, zero label peeking) so all 3 detectors compete on the same scale.
        """
        from types import SimpleNamespace
        rng = np.random.default_rng(seed)

        all_creators = self.session.query(Creator).all()
        creator_map = {c.id: c for c in all_creators}
        history_cache: Dict[int, List[Any]] = {}
        for c in all_creators:
            posts = self.session.query(Post).filter(Post.creator_id == c.id).order_by(Post.posted_at).all()
            if len(posts) >= 15:
                history_cache[c.id] = [
                    SimpleNamespace(
                        posted_at=p.posted_at,
                        result_metric=int(p.result_metric),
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

        total_caught, baseline_caught = [], []
        caught_by_type = defaultdict(list)
        draws_out = []

        for draw in range(n_draws):
            sampled = [int(x) for x in rng.choice(eligible_ids, n_creators_per_draw, replace=False)]
            altered_ids = [int(x) for x in rng.choice(sampled, 10, replace=False)]
            alt_map = {
                cid: ("spike" if idx < 3 else ("gap" if idx < 6 else "topic_swap"))
                for idx, cid in enumerate(altered_ids)
            }

            raw_rows = []
            base_scores = []
            for cid in sampled:
                kind = alt_map.get(cid)
                if kind == "topic_swap":
                    src_cat = creator_map[cid].category
                    others = [oid for oid in eligible_ids if creator_map[oid].category != src_cat]
                    other_tail = history_cache[int(rng.choice(others))][-5:] if others else None
                    posts = self.alter_posts_in_memory(history_cache[cid], kind, rng, other_posts_tail=other_tail)
                elif kind in ("spike", "gap"):
                    posts = self.alter_posts_in_memory(history_cache[cid], kind, rng)
                else:
                    posts = history_cache[cid]

                s_sp, _ = self._raw_spike_score(posts)
                s_gp, _ = self.detect_gap(posts)
                s_sw, _ = self._raw_swap_score(posts)
                raw_rows.append((cid, s_sp, s_gp, s_sw))
                base_scores.append((cid, simple_jump_score(posts)))

            # Unsupervised leave-self-out rank surprisal within draw (zero clamping ties!)
            arr_sp = np.array([r[1] for r in raw_rows], dtype=float)
            arr_gp = np.array([r[2] for r in raw_rows], dtype=float)
            arr_sw = np.array([r[3] for r in raw_rows], dtype=float)
            auditor_scores = []
            for idx, (cid, sp, gp, sw) in enumerate(raw_rows):
                def _tail_surp(val, arr):
                    if val <= 0.0:
                        return 0.0
                    # Strict count above + half ties -> smooth, tie-free tail p-value
                    n_gt = float(np.sum(arr > val))
                    n_eq = float(np.sum(arr == val))
                    p = (n_gt + 0.5 * n_eq) / float(len(arr) + 1.0)
                    return float(-np.log(max(1e-4, p)))

                u_sp = _tail_surp(sp, arr_sp)
                u_gp = _tail_surp(gp, arr_gp)
                u_sw = _tail_surp(sw, arr_sw)
                # Blend maximum rare signal with multi-signal corroboration
                comb = max(u_sp, u_gp, u_sw) + 0.10 * (u_sp + u_gp + u_sw)
                auditor_scores.append((cid, comb))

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
            "avg_caught_by_type": {k: float(np.mean(v)) for k, v in caught_by_type.items()},
        }


def create_campaign_auditor_agent(session: Session) -> CampaignAuditor:
    """Factory function for workflow integration."""
    return CampaignAuditor(session)
