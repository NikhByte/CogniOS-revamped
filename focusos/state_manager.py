"""Workload State Manager implementing state machine, 8-cycle temporal persistence,
hybrid 7-class ML + rule fusion, config threshold gating, and strict per-bucket target_pids isolation."""

from __future__ import annotations

from collections import deque
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from focusos.rules.process_vocab import (
    ALL_WORKLOAD_CLASSES,
    WORKLOAD_BUCKETS,
    is_protected_process,
    match_process_to_bucket,
)


ALL_SEVEN_CLASSES = (
    "idle",
    "browsing",
    "coding",
    "compilation",
    "gaming",
    "media_processing",
    "video_call",
)


def _build_probabilities(evaluation_scores: dict, winning_workload: str, winning_score: float) -> dict:
    """Builds a normalized 7-class probability distribution from deterministic scores."""
    raw = {cls: 0.0 for cls in ALL_SEVEN_CLASSES}
    if winning_workload == "IDLE":
        raw["idle"] = 1.0
        return raw

    for bucket, data in evaluation_scores.items():
        key = str(bucket).lower()
        if key in raw:
            raw[key] = max(0.0, float(data.get("score", 0.0)))

    win_key = str(winning_workload).lower()
    if win_key in raw:
        raw[win_key] = max(raw[win_key], max(0.0, float(winning_score)))

    total = sum(raw.values())
    if total <= 0.0:
        raw["idle"] = 1.0
        return raw

    return {k: round(v / total, 4) for k, v in raw.items()}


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


class WorkloadStateManager:
    """Manages workload transitions using 8-cycle temporal history, config thresholds, and hybrid ML+Rule fusion."""

    def __init__(self, history_len: int = None, persistence_count: int = None, cooldown_sec: int = None):
        self._custom_history_len = history_len
        self._custom_persistence_count = persistence_count
        self._custom_cooldown_sec = cooldown_sec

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
        self._has_external_ml = False
        self._last_valid_ml = (0.0, "IDLE", {})

        self.latest_metrics = {
            "cpu_attribution": 0.0,
            "ram_attribution": 0.0,
            "persistence_ratio": 0.0,
            "score": 0.0,
            "confidence": 100.0,
            "top_process": "N/A",
            "evidence": [],
            "target_pids": [],
            "ml_confidence": 100.0,
            "ml_workload": "IDLE",
            "ml_probabilities": _build_probabilities({}, "IDLE", 1.0),
            "score_source": "Rule Engine",
        }

    def _sync_live_config(self) -> None:
        if self._custom_persistence_count is None:
            self.persistence_count = max(1, int(getattr(config, "RULE_PERSISTENCE_COUNT", 3)))
        if self._custom_cooldown_sec is None:
            self.cooldown_sec = max(1, int(getattr(config, "RULE_COOLDOWN_SEC", 45)))
        if self._custom_history_len is None:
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
    def _effective_bucket_metrics(bucket: str, data: dict, system_metrics: dict) -> tuple[float, float]:
        """Computes effective CPU attribution (with single-thread per-core floor) and combined evidence."""
        raw_cpu_attr = float(data.get("cpu_attribution", 0.0) or 0.0)
        proc_count = int(data.get("process_count", 0) or 0)
        procs = data.get("matched_processes") or []
        total_cores = max(1, int(system_metrics.get("core_count") or 1))
        system_cpu = max(0.1, float(system_metrics.get("cpu_usage_percent", 0.0) or 0.0))

        eff_cpu_attr = raw_cpu_attr
        if proc_count > 0:
            proc_cpus = [
                float(p.get("cpu_percent", p.get("cpu", 0.0)) or 0.0)
                for p in procs
                if isinstance(p, dict)
            ]
            max_proc_cpu = max(proc_cpus, default=0.0)
            sum_proc_cpu = sum(proc_cpus)
            eff_procs = max(1, min(total_cores, proc_count))
            if max_proc_cpu > 0.0:
                single_core_pct = sum_proc_cpu if eff_procs == 1 else max(max_proc_cpu, sum_proc_cpu / eff_procs)
                if total_cores > 1 or proc_count == 1:
                    eff_cpu_attr = max(eff_cpu_attr, min(1.0, round(single_core_pct / 100.0, 4)))
            elif total_cores > 1 and proc_count == 1 and raw_cpu_attr > 0.0:
                # Reconstruct single-core saturation when caller passed host-normalized attribution only
                inferred_single_core = (raw_cpu_attr * system_cpu * total_cores) / 100.0
                eff_cpu_attr = max(eff_cpu_attr, min(1.0, round(inferred_single_core, 4)))

        if "combined_evidence" in data and data["combined_evidence"] is not None:
            combined_ev = float(data["combined_evidence"])
        else:
            ev_base = float(data.get("evidence_score", 0.0) or 0.0)
            if ev_base <= 0.0 and proc_count > 0:
                weight = 1.0 if bucket == "COMPILATION" else (
                    0.9 if bucket == "GAMING" else (
                        0.7 if bucket in ("CODING", "BROWSING") else 0.6
                    )
                )
                ev_base = proc_count * weight
            combined_ev = round(ev_base + (eff_cpu_attr * 2.0), 2) if proc_count > 0 else 0.0

        return eff_cpu_attr, combined_ev

    def update(self, evaluation_scores: dict, system_metrics: dict, ml_inference: dict = None) -> dict:
        """Updates temporal state with the latest deterministic rule engine evaluation snapshot."""
        if hasattr(config, "reload_config_overrides_if_changed"):
            config.reload_config_overrides_if_changed()
        self._sync_live_config()
        now = time.time()
        self.persistence_count = (
            self._custom_persistence_count
            if self._custom_persistence_count is not None
            else int(getattr(config, "RULE_PERSISTENCE_COUNT", 3))
        )
        self.cooldown_sec = (
            self._custom_cooldown_sec
            if self._custom_cooldown_sec is not None
            else int(getattr(config, "RULE_COOLDOWN_SEC", 45))
        )

        system_cpu = float(system_metrics.get("cpu_usage_percent", 0.0))
        idle_threshold = float(getattr(config, "RULE_IDLE_CPU_THRESHOLD", 10.0))
        attr_threshold = float(getattr(config, "RULE_ATTRIBUTION_THRESHOLD", 0.40))
        min_evidence = float(getattr(config, "RULE_MIN_EVIDENCE_SCORE", 1.5))

        # Track optional ml_inference metadata without ever overriding deterministic attribution,
        # and preserve last valid ml_* metadata when a stale window (is_valid=False) is passed.
        if ml_inference is not None and ml_inference.get("is_valid"):
            self._has_external_ml = True
            self._last_valid_ml = (
                float(ml_inference.get("confidence", 0.0)),
                str(ml_inference.get("workload", "IDLE")).upper(),
                ml_inference.get("probabilities", {}),
            )

        # Record active buckets in 8-cycle rolling window and compute persistence_ratio
        active_now: set[str] = {
            bucket
            for bucket, res in evaluation_scores.items()
            if res.get("process_count", 0) > 0 or float(res.get("cpu_attribution", 0.0)) > 0.0
        }
        self.bucket_history.append(active_now)
        persistence_map = self.get_persistence_ratios()

        # Check system IDLE: go IDLE if CPU is below idle threshold and no qualifying/active process bucket exists
        has_active_workload = any(
            res.get("process_count", 0) > 0 and (res.get("qualifies", False) or res.get("score", 0.0) > 0.2)
            for res in evaluation_scores.values()
        )

        if system_cpu < idle_threshold and not has_active_workload:
            if self.current_workload != "IDLE":
                self.current_state = WorkloadState.RESTORING
                self.current_workload = "IDLE"
                self.consecutive_count = 0
                self.last_state_change = now
            else:
                self.current_state = WorkloadState.IDLE

            self._has_external_ml = False
            self._last_valid_ml = (100.0, "IDLE", _build_probabilities(evaluation_scores, "IDLE", 1.0))
            idle_probs = self._last_valid_ml[2]
            self.latest_metrics = {
                "cpu_attribution": 0.0,
                "ram_attribution": 0.0,
                "persistence_ratio": persistence_map.get("IDLE", 0.0),
                "score": 0.0,
                "confidence": 100.0,
                "score_source": "Rule Engine",
                "top_process": "system",
                "evidence": [],
                "target_pids": [],
                "ml_confidence": 100.0,
                "ml_workload": "IDLE",
                "ml_probabilities": idle_probs,
            }
            self.history.append({"workload": "IDLE", "score": 0.0})
            return self.get_current_state()

        # Determine highest scoring candidate bucket from deterministic rule engine (never overridden by 4-class ML)
        candidate_workload = "UNKNOWN"
        top_res = None
        top_score = -1.0
        top_qualifies = False
        top_eff_cpu_attr = 0.0

        # First pass: prefer buckets meeting both RULE_ATTRIBUTION_THRESHOLD and RULE_MIN_EVIDENCE_SCORE
        for bucket, data in evaluation_scores.items():
            proc_count = int(data.get("process_count", 0) or 0)
            score_val = float(data.get("score", 0.0) or 0.0)
            if proc_count <= 0 and score_val <= 0.2:
                continue
            eff_cpu_attr, combined_ev = self._effective_bucket_metrics(bucket, data, system_metrics)
            qualifies = bool(proc_count > 0 and eff_cpu_attr >= attr_threshold and combined_ev >= min_evidence)
            if qualifies:
                if (not top_qualifies) or (score_val > top_score):
                    top_qualifies = True
                    top_score = score_val
                    candidate_workload = bucket
                    top_res = data
                    top_eff_cpu_attr = eff_cpu_attr
            elif not top_qualifies and score_val > 0.2 and score_val > top_score:
                top_score = score_val
                candidate_workload = bucket
                top_res = data
                top_eff_cpu_attr = eff_cpu_attr

        score_to_use = max(0.0, top_score)
        score_source = "Rule Engine"
        confidence_pct = round(min(100.0, max(0.0, max(score_to_use, top_eff_cpu_attr) * 100.0)), 2)
        probs = _build_probabilities(evaluation_scores, candidate_workload, score_to_use)

        if self._has_external_ml:
            out_ml_conf, out_ml_workload, out_ml_probs = self._last_valid_ml
        elif ml_inference is not None and not ml_inference.get("is_valid"):
            out_ml_conf, out_ml_workload, out_ml_probs = 0.0, "IDLE", probs
        else:
            out_ml_conf, out_ml_workload, out_ml_probs = confidence_pct, candidate_workload, probs

        winning_pers = persistence_map.get(candidate_workload, 0.0)
        self.history.append({"workload": candidate_workload, "score": score_to_use})

        evidence_items = []
        if top_res:
            matched_procs = [
                p for p in top_res.get("matched_processes", [])
                if isinstance(p, dict)
            ]
            # Filter target_pids strictly so ONLY processes matching the winning bucket receive mutations
            if candidate_workload in WORKLOAD_BUCKETS:
                winning_procs = [
                    p for p in matched_procs
                    if match_process_to_bucket(p.get("name", "")) == candidate_workload
                    and not is_protected_process(p.get("name", ""))
                ]
            elif candidate_workload == "UNKNOWN":
                winning_procs = [
                    p for p in matched_procs
                    if match_process_to_bucket(p.get("name", "")) is None
                    and not is_protected_process(p.get("name", ""))
                ]
            else:
                winning_procs = []

            top_proc_name = winning_procs[0]["name"] if winning_procs else (
                matched_procs[0].get("name", "N/A") if matched_procs else "N/A"
            )
            for p in winning_procs[:5]:
                cpu_pct = float(p.get("cpu_percent", 0.0) or 0.0)
                ram_mb = float(p.get("memory_rss_mb", 0.0) or 0.0)
                evidence_items.append(
                    f"{p['name']} (PID {p['pid']}) — CPU: {cpu_pct:.1f}%, RAM: {ram_mb:.0f} MB"
                )
            evidence_items.append(
                f"{top_res['process_count']} {candidate_workload} process(es) attributed — "
                f"CPU: {top_eff_cpu_attr:.0%}, RAM: {top_res['ram_attribution']:.0%}"
            )
            if self.consecutive_count >= 1:
                evidence_items.append(f"Sustained for {self.consecutive_count} consecutive cycles")
            if system_cpu >= float(getattr(config, "RULE_SYSTEM_CPU_CONTENTION", 35.0)):
                evidence_items.append(f"System CPU contention active: {system_cpu:.1f}%")

            target_pids = [
                p["pid"] for p in winning_procs
                if p.get("pid") is not None
            ]
            self.latest_metrics = {
                "cpu_attribution": top_eff_cpu_attr,
                "ram_attribution": top_res["ram_attribution"],
                "persistence_ratio": winning_pers,
                "score": score_to_use,
                "confidence": confidence_pct,
                "score_source": score_source,
                "top_process": top_proc_name,
                "evidence": evidence_items,
                "target_pids": target_pids,
                "ml_confidence": out_ml_conf,
                "ml_workload": out_ml_workload,
                "ml_probabilities": out_ml_probs,
            }
        else:
            self.latest_metrics = {
                "cpu_attribution": 0.0,
                "ram_attribution": 0.0,
                "persistence_ratio": winning_pers,
                "score": score_to_use,
                "confidence": confidence_pct,
                "score_source": score_source,
                "top_process": "system",
                "evidence": evidence_items,
                "target_pids": [],
                "ml_confidence": out_ml_conf,
                "ml_workload": out_ml_workload,
                "ml_probabilities": out_ml_probs,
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

        # Evaluate state transitions gated by RULE_ATTRIBUTION_THRESHOLD and RULE_MIN_EVIDENCE_SCORE
        if self.current_state == WorkloadState.RESTORING:
            if self.consecutive_count > 1:
                self.current_state = WorkloadState.OBSERVING
                self.last_state_change = now

        elif self.current_state == WorkloadState.OBSERVING:
            if top_qualifies and self.consecutive_count >= self.persistence_count:
                self.current_state = WorkloadState.CONFIRMED
                self.last_state_change = now

        elif self.current_state == WorkloadState.CONFIRMED:
            if not top_qualifies:
                self.current_state = WorkloadState.OBSERVING
                self.last_state_change = now

        elif self.current_state == WorkloadState.OPTIMIZED:
            time_in_opt = now - self.last_optimized_time
            if not top_qualifies and time_in_opt >= self.cooldown_sec:
                self.current_state = WorkloadState.OBSERVING
                self.last_state_change = now
            elif time_in_opt >= self.cooldown_sec and self.consecutive_count >= self.persistence_count:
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
            "confidence": self.latest_metrics.get("confidence", 0.0),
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
