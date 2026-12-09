"""Workload State Manager implementing state machine, 8-cycle temporal persistence,
hybrid 7-class ML + rule fusion, config threshold gating, and strict per-bucket target_pids isolation."""

from __future__ import annotations

from collections import deque
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from focusos.attribution import compute_workload_score
from focusos.rules.process_vocab import (
    ALL_WORKLOAD_CLASSES,
    WORKLOAD_BUCKETS,
    match_process_to_bucket,
)


class WorkloadState:
    IDLE = "IDLE"
    OBSERVING = "OBSERVING"
    CONFIRMED = "CONFIRMED"
    OPTIMIZED = "OPTIMIZED"
    RESTORING = "RESTORING"


def _normalize_wl(name: str | None) -> str:
    cleaned = str(name or "IDLE").strip().upper().replace(" ", "_").replace("-", "_")
    if cleaned == "COMPILING":
        return "COMPILATION"
    return cleaned


def _safe_float(val, default: float = 0.0) -> float:
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if out == out and abs(out) != float("inf") else default


def _is_ml_promotion_grounded(
    ml_workload: str | None,
    scored_buckets: dict[str, dict],
    system_metrics: dict,
    system_cpu: float,
    candidate_workload: str = "UNKNOWN",
) -> bool:
    """Gate noisy XGBoost overrides when deterministic process/host evidence contradicts them."""
    if ml_workload in (None, "IDLE", "UNKNOWN"):
        return False

    ml_bucket = scored_buckets.get(ml_workload) or {}
    ml_proc_count = int(ml_bucket.get("process_count", 0) or 0)
    browsing_bucket = scored_buckets.get("BROWSING") or {}
    browsing_procs = browsing_bucket.get("matched_processes") or []

    active_other_buckets = [
        b for b in ("CODING", "COMPILATION", "MEDIA_PROCESSING", "BROWSING", "VIDEO_CALL", "GAMING")
        if b != ml_workload and (scored_buckets.get(b, {}).get("process_count", 0) or 0) > 0
    ]

    if ml_workload == "GAMING":
        if ml_proc_count > 0:
            return True
        # Reject low/moderate desktop or IDE noise posing as GAMING without game processes.
        return candidate_workload == "UNKNOWN" and system_cpu >= 30.0 and not active_other_buckets

    if ml_workload == "VIDEO_CALL":
        if int((scored_buckets.get("VIDEO_CALL") or {}).get("process_count", 0) or 0) > 0:
            return True
        if not browsing_procs or candidate_workload not in ("UNKNOWN", "BROWSING"):
            return False
        browsing_cpu_attr = _safe_float(browsing_bucket.get("cpu_attribution", 0.0), 0.0)
        net_rate = _safe_float(system_metrics.get("net_rate_mb_s", 0.0), 0.0)
        udp_ratio = _safe_float(system_metrics.get("udp_tcp_ratio", 0.0), 0.0)
        # Require non-trivial browser CPU or sustained network stream before WebRTC promotion.
        return browsing_cpu_attr >= 0.15 or net_rate >= 0.15 or udp_ratio >= 0.60

    if candidate_workload not in ("UNKNOWN", ml_workload):
        return ml_proc_count > 0
    return ml_proc_count > 0 or not active_other_buckets


class WorkloadStateManager:
    """Manages workload transitions using 8-cycle temporal history, config thresholds, and hybrid ML+Rule fusion."""

    def __init__(self, history_len: int = None, persistence_count: int = None, cooldown_sec: int = None):
        self._explicit_history_len = history_len
        self._explicit_persistence_count = persistence_count
        self._explicit_cooldown_sec = cooldown_sec

        self.history_len = max(1, int(history_len or getattr(config, "RULE_HISTORY_LEN", 8)))
        self.persistence_count = max(1, int(persistence_count or getattr(config, "RULE_PERSISTENCE_COUNT", 3)))
        self.cooldown_sec = max(1, int(cooldown_sec or getattr(config, "RULE_COOLDOWN_SEC", 45)))

        self.history = deque(maxlen=self.history_len)
        self.bucket_history: deque[set[str]] = deque(maxlen=self.history_len)
        self.current_state = WorkloadState.IDLE
        self.current_workload = "IDLE"
        self.consecutive_count = 0
        self.last_state_change = time.time()
        self.last_optimized_time = 0.0

        self.latest_metrics = {
            "cpu_attribution": 0.0,
            "ram_attribution": 0.0,
            "persistence_ratio": 0.0,
            "score": 0.0,
            "top_process": "N/A",
            "evidence": [],
            "target_pids": [],
            "ml_confidence": 0.0,
            "ml_workload": "IDLE",
            "ml_probabilities": {},
            "score_source": "Rule Engine",
        }

    def _sync_live_config(self) -> None:
        if self._explicit_persistence_count is None:
            self.persistence_count = max(1, int(getattr(config, "RULE_PERSISTENCE_COUNT", 3)))
        if self._explicit_cooldown_sec is None:
            self.cooldown_sec = max(1, int(getattr(config, "RULE_COOLDOWN_SEC", 45)))
        if self._explicit_history_len is None:
            cfg_len = max(1, int(getattr(config, "RULE_HISTORY_LEN", 8)))
            if cfg_len != self.history_len:
                self.history_len = cfg_len
                self.history = deque(self.history, maxlen=self.history_len)
                self.bucket_history = deque(self.bucket_history, maxlen=self.history_len)

    def get_persistence_ratios(self, extra_active: set[str] | None = None) -> dict[str, float]:
        """Compute 8-cycle rolling persistence_ratio = active_cycles / RULE_HISTORY_LEN per bucket."""
        window = max(1, self.history_len)
        snapshots = list(self.bucket_history)
        if extra_active is not None:
            snapshots = (snapshots + [extra_active])[-window:]
        ratios: dict[str, float] = {}
        tracked = set(ALL_WORKLOAD_CLASSES) | {"UNKNOWN"}
        for b in tracked:
            active_cycles = sum(1 for snap in snapshots if b in snap)
            ratios[b] = round(min(1.0, max(0.0, active_cycles / float(window))), 4)
        return ratios

    @staticmethod
    def _filter_bucket_pids(bucket_name: str, bucket_data: dict | None) -> list[int]:
        """Strictly restrict target_pids to processes matching the winning 7-class bucket."""
        if bucket_name not in WORKLOAD_BUCKETS or not bucket_data:
            return []
        pids: list[int] = []
        for p in bucket_data.get("matched_processes", []):
            if not isinstance(p, dict):
                continue
            pid = p.get("pid")
            if pid is None:
                continue
            p_name = str(p.get("name") or "")
            if match_process_to_bucket(p_name) == bucket_name:
                pids.append(pid)
        return pids

    def update(self, evaluation_scores: dict, system_metrics: dict, ml_inference: dict = None) -> dict:
        """Updates temporal state with the latest rule engine and 7-class ML evaluation snapshot."""
        self._sync_live_config()
        now = time.time()
        system_cpu = float(system_metrics.get("cpu_usage_percent", 0.0))
        idle_threshold = float(getattr(config, "RULE_IDLE_CPU_THRESHOLD", 10.0))
        attribution_threshold = float(getattr(config, "RULE_ATTRIBUTION_THRESHOLD", 0.40))
        min_evidence_score = float(getattr(config, "RULE_MIN_EVIDENCE_SCORE", 1.5))
        contention_threshold = float(getattr(config, "RULE_SYSTEM_CPU_CONTENTION", 35.0))

        # Parse 7-class ML inference if provided
        ml_workload = None
        ml_conf = 0.0
        ml_valid = False
        prev_ml_conf = self.latest_metrics.get("ml_confidence", 0.0)
        prev_ml_workload = self.latest_metrics.get("ml_workload", "IDLE")
        prev_ml_probs = self.latest_metrics.get("ml_probabilities", {})
        if ml_inference and ml_inference.get("is_valid"):
            ml_workload = _normalize_wl(ml_inference.get("workload", "IDLE"))
            ml_conf = float(ml_inference.get("confidence", 0.0))
            ml_valid = True
            prev_ml_conf = ml_conf
            prev_ml_workload = ml_workload
            prev_ml_probs = ml_inference.get("probabilities", {})
            self.latest_metrics["ml_confidence"] = ml_conf
            self.latest_metrics["ml_workload"] = ml_workload
            self.latest_metrics["ml_probabilities"] = prev_ml_probs

        # Record active buckets in 8-cycle rolling window and compute persistence_ratio
        active_now: set[str] = {
            bucket
            for bucket, res in evaluation_scores.items()
            if res.get("process_count", 0) > 0 or float(res.get("cpu_attribution", 0.0)) > 0.0
        }
        if ml_valid and ml_conf >= 0.60 and ml_workload and ml_workload != "IDLE":
            active_now.add(ml_workload)
        self.bucket_history.append(active_now)
        persistence_map = self.get_persistence_ratios()

        # Enrich bucket scores with 8-cycle persistence_ratio
        scored_buckets: dict[str, dict] = {}
        for bucket, raw_data in evaluation_scores.items():
            data = dict(raw_data)
            p_ratio = persistence_map.get(bucket, 0.0)
            data["persistence_ratio"] = p_ratio
            cpu_attr = float(data.get("cpu_attribution", 0.0))
            ram_attr = float(data.get("ram_attribution", 0.0))
            ev_score = float(data.get("evidence_score", 0.0))
            if cpu_attr > 0.0 or ram_attr > 0.0 or ev_score > 0.0:
                recomputed = compute_workload_score(cpu_attr, ram_attr, ev_score, persistence_ratio=p_ratio)
                # Preserve caller-supplied score when higher only if raw_data omitted attribution components
                data["score"] = recomputed
            data["qualified"] = bool(
                cpu_attr >= attribution_threshold or ev_score >= min_evidence_score
            )
            scored_buckets[bucket] = data

        # Check system IDLE: go IDLE if CPU is below idle threshold and neither rules nor grounded ML show an active workload
        has_active_workload = any(
            res.get("qualified") and (res.get("process_count", 0) > 0 or res.get("score", 0.0) > 0.05)
            for res in scored_buckets.values()
        ) or (
            bool(ml_valid and ml_conf >= 0.70 and ml_workload not in (None, "IDLE", "UNKNOWN"))
            and _is_ml_promotion_grounded(ml_workload, scored_buckets, system_metrics, system_cpu)
        )

        if system_cpu < idle_threshold and not has_active_workload:
            if self.current_workload != "IDLE":
                self.current_state = WorkloadState.RESTORING
                self.current_workload = "IDLE"
                self.consecutive_count = 0
                self.last_state_change = now
            else:
                self.current_state = WorkloadState.IDLE

            idle_score = ml_conf if (ml_valid and ml_workload == "IDLE") else 0.0
            self.latest_metrics.update({
                "cpu_attribution": 0.0,
                "ram_attribution": 0.0,
                "persistence_ratio": persistence_map.get("IDLE", 0.0),
                "score": idle_score,
                "score_source": "XGBoost ML Model" if (ml_valid and ml_workload == "IDLE") else "Rule Engine",
                "top_process": "N/A",
                "evidence": [],
                "target_pids": [],
            })
            self.history.append({"workload": "IDLE", "score": idle_score})
            return self.get_current_state()

        # Select highest-scoring bucket that satisfies RULE_ATTRIBUTION_THRESHOLD or RULE_MIN_EVIDENCE_SCORE
        candidate_workload = "UNKNOWN"
        top_res = None
        top_score = -1.0

        for bucket, data in scored_buckets.items():
            if not data.get("qualified"):
                continue
            if data["score"] > top_score and (data.get("process_count", 0) > 0 or data["score"] > 0.2):
                top_score = data["score"]
                candidate_workload = bucket
                top_res = data

        # Hybrid 7-class ML + Rule Engine fusion:
        # 1. If no rule bucket met RULE_ATTRIBUTION_THRESHOLD / RULE_MIN_EVIDENCE_SCORE (or score < 0.30)
        #    and the 7-class XGBoost model is confident, adopt ML's predicted 7-class workload.
        # 2. If Rule Engine only matched BROWSING via browser tabs while 7-class ML confidently detects
        #    WebRTC VIDEO_CALL (symmetric UDP stream inside browser), disambiguate to VIDEO_CALL and
        #    carry forward the active BROWSING host carrier processes so the call browser is prioritized.
        # 3. If both Rule Engine and 7-class ML agree on the same workload, fuse confidence.
        webrtc_carrier_res = None
        if (
            (candidate_workload == "UNKNOWN" or top_score < 0.30)
            and ml_valid
            and ml_conf >= 0.60
            and _is_ml_promotion_grounded(
                ml_workload,
                scored_buckets,
                system_metrics,
                system_cpu,
                candidate_workload=candidate_workload,
            )
        ):
            candidate_workload = ml_workload
            score_to_use = ml_conf
            score_source = "XGBoost ML Model"
            if candidate_workload == "VIDEO_CALL" and scored_buckets.get("BROWSING", {}).get("matched_processes"):
                webrtc_carrier_res = scored_buckets["BROWSING"]
        elif (
            candidate_workload == "BROWSING"
            and ml_valid
            and ml_workload == "VIDEO_CALL"
            and ml_conf >= 0.75
            and _is_ml_promotion_grounded(
                "VIDEO_CALL",
                scored_buckets,
                system_metrics,
                system_cpu,
                candidate_workload="BROWSING",
            )
        ):
            webrtc_carrier_res = top_res
            candidate_workload = "VIDEO_CALL"
            score_to_use = ml_conf
            score_source = "XGBoost ML Model"
        elif ml_valid and ml_workload == candidate_workload:
            score_to_use = max(top_score, ml_conf)
            score_source = "XGBoost ML Model" if ml_conf >= top_score else "Rule Engine"
        else:
            score_to_use = max(0.0, top_score)
            score_source = "Rule Engine"

        # Resolve bucket metrics strictly for the winning candidate_workload, preserving
        # qualified BROWSING carrier PIDs only when WebRTC promotes a browser session to VIDEO_CALL.
        winning_res = scored_buckets.get(candidate_workload) if candidate_workload in scored_buckets else None
        carrier_bucket = None
        if (
            candidate_workload == "VIDEO_CALL"
            and (not winning_res or not winning_res.get("matched_processes"))
            and webrtc_carrier_res is not None
        ):
            winning_res = webrtc_carrier_res
            carrier_bucket = "BROWSING"
        winning_pers = persistence_map.get(candidate_workload, 0.0)
        self.history.append({"workload": candidate_workload, "score": score_to_use})

        evidence_items = []
        if ml_valid and ml_conf > 0.0:
            if ml_workload == candidate_workload:
                evidence_items.append(
                    f"XGBoost Classifier: {ml_workload} ({ml_conf * 100:.1f}% confidence)"
                )
            else:
                evidence_items.append(
                    f"XGBoost Network Signature: {ml_workload} ({ml_conf * 100:.1f}%) — overridden by active {candidate_workload} process load"
                )

        pid_filter_bucket = carrier_bucket or candidate_workload
        target_pids = self._filter_bucket_pids(pid_filter_bucket, winning_res)

        if winning_res and winning_res.get("matched_processes"):
            matched_procs = [
                p for p in winning_res["matched_processes"]
                if pid_filter_bucket not in WORKLOAD_BUCKETS
                or match_process_to_bucket(str(p.get("name") or "")) == pid_filter_bucket
            ]
            top_proc_name = matched_procs[0]["name"] if matched_procs else "system"
            for p in matched_procs[:5]:
                cpu_pct = float(p.get("cpu_percent", 0.0))
                ram_mb = float(p.get("memory_rss_mb", 0.0))
                evidence_items.append(
                    f"{p['name']} (PID {p['pid']}) — CPU: {cpu_pct:.1f}%, RAM: {ram_mb:.0f} MB"
                )
            evidence_items.append(
                f"{len(matched_procs)} {candidate_workload} process(es) attributed — "
                f"CPU: {winning_res['cpu_attribution']:.0%}, RAM: {winning_res['ram_attribution']:.0%}"
            )
            if self.consecutive_count >= 1:
                evidence_items.append(f"Sustained for {self.consecutive_count} consecutive cycles (8-cycle persistence: {winning_pers:.0%})")
            if system_cpu >= contention_threshold:
                evidence_items.append(f"System CPU contention active: {system_cpu:.1f}%")

            self.latest_metrics = {
                "cpu_attribution": winning_res["cpu_attribution"],
                "ram_attribution": winning_res["ram_attribution"],
                "persistence_ratio": winning_pers,
                "score": score_to_use,
                "score_source": score_source,
                "top_process": top_proc_name,
                "evidence": evidence_items,
                "target_pids": target_pids,
                "ml_confidence": prev_ml_conf,
                "ml_workload": prev_ml_workload,
                "ml_probabilities": prev_ml_probs,
            }
        else:
            self.latest_metrics = {
                "cpu_attribution": float(winning_res["cpu_attribution"]) if winning_res else 0.0,
                "ram_attribution": float(winning_res["ram_attribution"]) if winning_res else 0.0,
                "persistence_ratio": winning_pers,
                "score": score_to_use,
                "score_source": score_source,
                "top_process": "system",
                "evidence": evidence_items,
                "target_pids": target_pids,
                "ml_confidence": prev_ml_conf,
                "ml_workload": prev_ml_workload,
                "ml_probabilities": prev_ml_probs,
            }

        # Track consecutive occurrences of the top workload
        if candidate_workload == self.current_workload:
            self.consecutive_count += 1
        else:
            prev_state = self.current_state
            self.current_workload = candidate_workload
            self.consecutive_count = 1
            if prev_state == WorkloadState.OPTIMIZED:
                self.current_state = WorkloadState.RESTORING
                self.last_state_change = now
            else:
                self.current_state = WorkloadState.OBSERVING

        # Evaluate state transitions
        if self.current_state == WorkloadState.RESTORING:
            if self.consecutive_count > 1:
                self.current_state = WorkloadState.OBSERVING
                self.last_state_change = now

        elif self.current_state == WorkloadState.OBSERVING:
            if candidate_workload != "UNKNOWN" and self.consecutive_count >= self.persistence_count:
                self.current_state = WorkloadState.CONFIRMED
                self.last_state_change = now

        elif self.current_state == WorkloadState.OPTIMIZED:
            time_in_opt = now - self.last_optimized_time
            if time_in_opt >= self.cooldown_sec and self.consecutive_count >= self.persistence_count:
                pass
            elif self.consecutive_count == 1:
                self.current_state = WorkloadState.OBSERVING

        return self.get_current_state()

    def mark_optimized(self):
        """Called when optimization policies have been successfully applied."""
        self.current_state = WorkloadState.OPTIMIZED
        self.last_optimized_time = time.time()

    def get_current_state(self) -> dict:
        """Returns clean representation of current state."""
        return {
            "workload": self.current_workload,
            "state": self.current_state,
            "consecutive_cycles": self.consecutive_count,
            "cpu_attribution": self.latest_metrics.get("cpu_attribution", 0.0),
            "ram_attribution": self.latest_metrics.get("ram_attribution", 0.0),
            "persistence_ratio": self.latest_metrics.get("persistence_ratio", 0.0),
            "score": self.latest_metrics.get("score", 0.0),
            "score_source": self.latest_metrics.get("score_source", "Rule Engine"),
            "top_process": self.latest_metrics.get("top_process", "N/A"),
            "evidence": self.latest_metrics.get("evidence", []),
            "target_pids": self.latest_metrics.get("target_pids", []),
            "ml_confidence": self.latest_metrics.get("ml_confidence", 0.0),
            "ml_workload": self.latest_metrics.get("ml_workload", "IDLE"),
            "ml_probabilities": self.latest_metrics.get("ml_probabilities", {}),
        }


if __name__ == "__main__":
    sm = WorkloadStateManager(persistence_count=3)
    dummy_eval = {
        "COMPILATION": {
            "cpu_attribution": 0.8,
            "ram_attribution": 0.3,
            "evidence_score": 2.0,
            "score": 0.75,
            "process_count": 2,
            "matched_processes": [{"pid": 123, "name": "gcc", "cpu_percent": 60.0, "memory_rss_mb": 100.0}],
        }
    }
    dummy_sys = {"cpu_usage_percent": 85.0}

    st1 = sm.update(dummy_eval, dummy_sys)
    assert st1["state"] == WorkloadState.OBSERVING
    assert st1["consecutive_cycles"] == 1

    st2 = sm.update(dummy_eval, dummy_sys)
    assert st2["state"] == WorkloadState.OBSERVING
    assert st2["consecutive_cycles"] == 2

    st3 = sm.update(dummy_eval, dummy_sys)
    assert st3["state"] == WorkloadState.CONFIRMED
    assert st3["consecutive_cycles"] == 3

    print(f"[✔] state_manager tests passed successfully. State: {st3['state']}, Workload: {st3['workload']}")
