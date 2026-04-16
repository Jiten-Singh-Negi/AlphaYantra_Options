"""
monitor/drift_monitor.py  — AlphaYantra v9
───────────────────────────────────────────────────────────────────
Phase 5: Asynchronous MLOps Circuit Breaker

Runs on a SEPARATE DAEMON THREAD to prevent ANY latency impact
on the execution engine's trade loop.

Tri-Layer Drift Monitoring:
  Layer 1 — Data Drift:      Population Stability Index (PSI)
  Layer 2 — Concept Drift:   Brier Score + Expected Calibration Error
  Layer 3 — Infra Drift:     WebSocket latency + packet-drop rate

Event-Driven (CPU-Efficient):
  Drift math is only computed during:
    a) HMM regime shifts (state changes between bars)
    b) Massive ΔIV spikes (|ΔIV| > IV_SPIKE_THRESHOLD)
  This prevents constant redcomputation on every tick.

Circuit Breaker State Machine:
  LIVE → PAPER_ONLY: when any drift layer exceeds threshold
  PAPER_ONLY → LIVE: auto-resume after N consecutive clean windows
  HALTED: permanent halt (requires manual reset)
"""

from __future__ import annotations

import threading
import time
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable
from zoneinfo import ZoneInfo

import numpy as np
from loguru import logger

IST = ZoneInfo("Asia/Kolkata")

# ── Drift thresholds ─────────────────────────────────────────────────────────
PSI_ALERT_THRESHOLD        = 0.25    # PSI > 0.25 → significant feature drift
BRIER_ALERT_THRESHOLD      = 0.35    # Brier score > 0.35 → model misfiring
ECE_ALERT_THRESHOLD        = 0.15    # ECE > 0.15 → calibration broken
LATENCY_ALERT_MS           = 500.0   # >500ms WS latency → infra issue
PACKET_DROP_ALERT_PER_MIN  = 3       # >3 drops/min → connection unreliable
IV_SPIKE_THRESHOLD         = 0.03    # |ΔIV| > 3% → trigger drift check

# ── Auto-resume ──────────────────────────────────────────────────────────────
AUTO_RESUME_CLEAN_WINDOWS  = 5       # consecutive clean windows needed to resume

DRIFT_LOG_FILE = Path("data/drift_log.jsonl")


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 1: POPULATION STABILITY INDEX (PSI)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_psi(
    reference: np.ndarray,
    current:   np.ndarray,
    n_bins:    int = 10,
) -> float:
    """
    Population Stability Index (PSI) for a single feature.

    PSI = Σ [ (P_cur - P_ref) × ln(P_cur / P_ref) ]

    Interpretation:
      PSI < 0.10 → No significant shift
      0.10–0.25  → Moderate shift (monitor closely)
      > 0.25     → Significant shift — model inputs have drifted

    Args:
        reference: 1D array — training distribution of a feature
        current:   1D array — recent inference distribution
        n_bins:    number of equal-width bins

    Returns:
        PSI value (float)
    """
    eps = 1e-8

    # Build bin edges from the reference distribution
    lo  = min(reference.min(), current.min())
    hi  = max(reference.max(), current.max())
    if hi - lo < eps:
        return 0.0   # constant feature — no drift by definition

    bins    = np.linspace(lo, hi, n_bins + 1)
    ref_pct = np.histogram(reference, bins=bins)[0] / max(len(reference), 1)
    cur_pct = np.histogram(current,   bins=bins)[0] / max(len(current),   1)

    # Clip zeros to eps to avoid log(0)
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)

    # Renormalise after clipping
    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 6)


def compute_portfolio_psi(
    ref_features: dict[str, np.ndarray],
    cur_features: dict[str, np.ndarray],
    n_bins:       int = 10,
) -> dict:
    """
    Compute PSI for all features in the feature matrix.

    Args:
        ref_features: {feature_name: reference_array}
        cur_features: {feature_name: current_array}

    Returns:
        {
          "feature_psi": {name: psi_value},
          "max_psi":     float,
          "mean_psi":    float,
          "drifted_features": [names with PSI > threshold],
          "alert":       bool,
        }
    """
    feature_psi    = {}
    drifted        = []

    common_keys = set(ref_features.keys()) & set(cur_features.keys())
    for name in common_keys:
        ref = np.array(ref_features[name], dtype=float)
        cur = np.array(cur_features[name], dtype=float)
        if len(ref) < 10 or len(cur) < 5:
            continue
        psi = compute_psi(ref, cur, n_bins=n_bins)
        feature_psi[name] = psi
        if psi > PSI_ALERT_THRESHOLD:
            drifted.append(name)

    max_psi  = max(feature_psi.values()) if feature_psi else 0.0
    mean_psi = float(np.mean(list(feature_psi.values()))) if feature_psi else 0.0

    return {
        "feature_psi":      feature_psi,
        "max_psi":          round(max_psi, 5),
        "mean_psi":         round(mean_psi, 5),
        "drifted_features": drifted,
        "alert":            len(drifted) > 0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 2: CONCEPT DRIFT (BRIER SCORE + ECE)
# ═══════════════════════════════════════════════════════════════════════════════

class ConceptDriftTracker:
    """
    Tracks model calibration quality using a rolling window of predictions.

    Metrics:
      Brier Score  = mean[(p_pred - y_true)²]
        0.0 = perfect, 0.25 = random, > 0.35 = significantly miscalibrated
      ECE (Expected Calibration Error)
        Average |accuracy - confidence| across bins
    """

    def __init__(self, window: int = 50):
        self.window     = window
        self.probs      : deque = deque(maxlen=window)
        self.outcomes   : deque = deque(maxlen=window)

    def record(self, predicted_prob: float, actual_outcome: int):
        """
        Record a prediction + actual outcome.
        Call this after each trade is closed.

        Args:
            predicted_prob: calibrated win probability at trade entry
            actual_outcome: 1 if trade won (upper barrier hit), 0 if lost
        """
        self.probs.append(float(predicted_prob))
        self.outcomes.append(int(actual_outcome))

    def compute(self) -> dict:
        """
        Compute drift metrics from the rolling window.

        Returns:
            {
              "brier_score": float,
              "ece":         float,
              "n_samples":   int,
              "alert_brier": bool,
              "alert_ece":   bool,
              "alert":       bool,
            }
        """
        n = len(self.probs)
        if n < 5:
            return {
                "brier_score": 0.0, "ece": 0.0, "n_samples": n,
                "alert_brier": False, "alert_ece": False, "alert": False,
                "note": "Insufficient samples",
            }

        probs    = np.array(self.probs,    dtype=float)
        outcomes = np.array(self.outcomes, dtype=float)

        # Brier Score
        brier = float(np.mean((probs - outcomes) ** 2))

        # ECE across 10 bins
        ece   = 0.0
        edges = np.linspace(0, 1, 11)
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() == 0:
                continue
            acc  = outcomes[mask].mean()
            conf = probs[mask].mean()
            ece += mask.sum() / n * abs(acc - conf)

        alert_brier = brier > BRIER_ALERT_THRESHOLD
        alert_ece   = ece   > ECE_ALERT_THRESHOLD

        return {
            "brier_score": round(brier, 4),
            "ece":         round(ece,   4),
            "n_samples":   n,
            "alert_brier": alert_brier,
            "alert_ece":   alert_ece,
            "alert":       alert_brier or alert_ece,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 3: INFRASTRUCTURE DRIFT (WS LATENCY + PACKET DROPS)
# ═══════════════════════════════════════════════════════════════════════════════

class InfraDriftTracker:
    """
    Monitors WebSocket connection health.

    Metrics:
      latency_ms:      Time between tick reception (moving average)
      packet_drops:    Count of missed expected ticks per minute
    """

    def __init__(self, window: int = 60):
        self.window         = window             # seconds of history
        self._latencies_ms  : deque = deque(maxlen=window)
        self._drop_times    : deque = deque(maxlen=1000)
        self._last_tick_ts  : Optional[float] = None

    def record_tick(self, ts: Optional[float] = None):
        """Record a tick arrival. ts = time.time() at receipt."""
        now = ts or time.time()
        if self._last_tick_ts is not None:
            gap_ms = (now - self._last_tick_ts) * 1000
            self._latencies_ms.append(gap_ms)
        self._last_tick_ts = now

    def record_drop(self):
        """Call when a heartbeat timeout or packet gap is detected."""
        self._drop_times.append(time.time())

    def compute(self) -> dict:
        """Compute infra health metrics."""
        avg_latency = float(np.mean(self._latencies_ms)) if self._latencies_ms else 0.0
        max_latency = float(np.max(self._latencies_ms))  if self._latencies_ms else 0.0

        # Drops in the last 60 seconds
        cutoff      = time.time() - 60
        recent_drops = sum(1 for t in self._drop_times if t > cutoff)

        alert_latency = avg_latency > LATENCY_ALERT_MS
        alert_drops   = recent_drops > PACKET_DROP_ALERT_PER_MIN

        return {
            "avg_latency_ms":  round(avg_latency, 1),
            "max_latency_ms":  round(max_latency, 1),
            "drops_per_min":   recent_drops,
            "n_samples":       len(self._latencies_ms),  # FIX: required for zero-log skipping check
            "alert_latency":   alert_latency,
            "alert_drops":     alert_drops,
            "alert":           alert_latency or alert_drops,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# DRIFT MONITOR (Daemon Thread Orchestrator)
# ═══════════════════════════════════════════════════════════════════════════════

class DriftMonitor:
    """
    Async tri-layer drift monitor with circuit breaker.

    Lifecycle:
        monitor = DriftMonitor(engine, ref_features, check_interval=60)
        monitor.start()   # starts daemon thread
        monitor.stop()    # graceful shutdown

    Event triggers (efficient — not polling every tick):
        monitor.on_hmm_shift(old_state, new_state)   # on HMM state transition
        monitor.on_iv_spike(delta_iv)                 # on large IV move
        monitor.on_tick()                             # updates infra tracker
        monitor.on_trade_closed(prob, outcome)        # updates concept drift

    Auto-resume:
        After circuit break → PAPER_ONLY, the monitor counts clean windows.
        When AUTO_RESUME_CLEAN_WINDOWS consecutive windows pass all checks,
        it calls engine.set_state(LIVE) automatically.
    """

    def __init__(
        self,
        engine,                                    # ExecutionEngine instance
        ref_features:       dict[str, np.ndarray], # training distribution
        check_interval:     int  = 60,             # seconds between scheduled checks
        on_circuit_break:   Optional[Callable]  = None,   # external notify callback
        on_circuit_resume:  Optional[Callable]  = None,
    ):
        from options.options_engine import STATE_PAPER_ONLY, STATE_LIVE

        self.STATE_PAPER_ONLY = STATE_PAPER_ONLY
        self.STATE_LIVE       = STATE_LIVE

        self.engine           = engine
        self.ref_features     = ref_features
        self.check_interval   = check_interval
        self.on_circuit_break = on_circuit_break
        self.on_circuit_resume = on_circuit_resume

        # Sub-trackers
        self.concept_drift  = ConceptDriftTracker(window=50)
        self.infra_drift    = InfraDriftTracker(window=120)

        # Rolling feature buffer for PSI (recent inference features)
        self._cur_feature_buffer: dict[str, deque] = {
            k: deque(maxlen=200) for k in ref_features
        }

        # Circuit breaker state
        self._clean_windows     = 0
        self._circuit_broken    = False
        self._last_hmm_state    = -1
        self._last_check_ts     = 0.0
        self._force_check       = threading.Event()

        # Thread control
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock    = threading.Lock()

        # Drift history log
        DRIFT_LOG_FILE.parent.mkdir(exist_ok=True, parents=True)

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._run_loop, daemon=True, name="DriftMonitor"
        )
        self._thread.start()
        logger.info(f"DriftMonitor started (interval={self.check_interval}s)")

    def stop(self):
        self._running = False
        self._force_check.set()
        logger.info("DriftMonitor stopped")

    # ── Event triggers (called from main execution thread) ───────────────────

    def on_tick(self):
        """Call on every received tick to update infra latency tracker."""
        self.infra_drift.record_tick()

    def on_packet_drop(self):
        """Call when heartbeat timeout detected."""
        self.infra_drift.record_drop()

    def on_iv_spike(self, delta_iv: float):
        """Call when |ΔIV| > IV_SPIKE_THRESHOLD. Triggers immediate check."""
        if abs(delta_iv) > IV_SPIKE_THRESHOLD:
            logger.debug(f"DriftMonitor: ΔIV spike {delta_iv:.3%} — forcing drift check")
            self._force_check.set()

    def on_hmm_shift(self, old_state: int, new_state: int):
        """Call when HMM transitions state. Triggers immediate check."""
        if old_state != new_state and old_state >= 0:
            logger.debug(f"DriftMonitor: HMM shift {old_state}→{new_state} — forcing drift check")
            self._force_check.set()
        self._last_hmm_state = new_state

    def on_trade_closed(self, predicted_prob: float, actual_outcome: int):
        """Call after each trade closes to update concept drift tracker."""
        self.concept_drift.record(predicted_prob, actual_outcome)

    def update_features(self, current_features: dict[str, float]):
        """
        Called on each inference bar to collect the current feature vector.
        Feeds the PSI calculation buffer.
        """
        with self._lock:
            for k, v in current_features.items():
                if k in self._cur_feature_buffer:
                    self._cur_feature_buffer[k].append(v)

    # ── Main monitor loop ────────────────────────────────────────────────────

    def _run_loop(self):
        while self._running:
            # Wait either for force_check event or scheduled interval
            triggered = self._force_check.wait(timeout=self.check_interval)
            self._force_check.clear()

            if not self._running:
                break

            self._run_check(event_driven=triggered)

    def _run_check(self, event_driven: bool = False):
        """Execute full tri-layer drift check."""
        ts = datetime.now(IST).isoformat()
        trigger = "event" if event_driven else "scheduled"
        logger.debug(f"DriftMonitor: running {trigger} drift check @ {ts}")

        # ── Layer 1: Data Drift (PSI) ────────────────────────────────────────
        with self._lock:
            cur_features = {
                k: np.array(list(v), dtype=float)
                for k, v in self._cur_feature_buffer.items()
                if len(v) >= 5
            }

        psi_report = compute_portfolio_psi(self.ref_features, cur_features)

        # ── Layer 2: Concept Drift ───────────────────────────────────────────
        concept_report = self.concept_drift.compute()

        # ── Layer 3: Infra Drift ─────────────────────────────────────────────
        infra_report = self.infra_drift.compute()

        # ── Aggregate alert ──────────────────────────────────────────────────
        any_alert = (
            psi_report["alert"]     or
            concept_report["alert"] or
            infra_report["alert"]
        )

        # ── Circuit breaker logic ────────────────────────────────────────────
        if any_alert:
            self._clean_windows = 0
            if not self._circuit_broken:
                self._trigger_circuit_break(psi_report, concept_report, infra_report)
        else:
            self._clean_windows += 1
            logger.debug(f"DriftMonitor: clean window #{self._clean_windows}/{AUTO_RESUME_CLEAN_WINDOWS}")

            if self._circuit_broken and self._clean_windows >= AUTO_RESUME_CLEAN_WINDOWS:
                self._trigger_auto_resume()

        # ── Log to JSONL ─────────────────────────────────────────────────────
        # FIX: Avoid "zero state" log spam during market off-hours.
        # Only log if we have actual data (>0 samples) OR if there is an alert.
        has_data = (
            len(psi_report.get("feature_psi", {})) > 0 or
            concept_report.get("n_samples", 0) > 0 or
            infra_report.get("n_samples", 0) > 0  # if infra tracks n_samples
        )
        
        if not has_data and not any_alert:
            # Skip logging empty state to save disk space
            return

        log_entry = {
            "ts":          ts,
            "trigger":     trigger,
            "psi":         psi_report,
            "concept":     concept_report,
            "infra":       infra_report,
            "any_alert":   any_alert,
            "clean_wins":  self._clean_windows,
            "circuit_on":  self._circuit_broken,
        }
        try:
            with open(DRIFT_LOG_FILE, "a") as f:
                f.write(json.dumps(log_entry, default=str) + "\n")
        except Exception as e:
            logger.debug(f"DriftMonitor: log write error: {e}")

    def _trigger_circuit_break(self, psi_rep, concept_rep, infra_rep):
        """Drop execution to PAPER_ONLY."""
        self._circuit_broken = True
        reasons = []
        if psi_rep["alert"]:
            reasons.append(f"Data drift (max_PSI={psi_rep['max_psi']:.3f}): {psi_rep['drifted_features']}")
        if concept_rep["alert"]:
            reasons.append(
                f"Concept drift (Brier={concept_rep['brier_score']:.3f}  "
                f"ECE={concept_rep['ece']:.3f})"
            )
        if infra_rep["alert"]:
            reasons.append(
                f"Infra drift (latency={infra_rep['avg_latency_ms']:.0f}ms  "
                f"drops/min={infra_rep['drops_per_min']})"
            )

        reason_str = " | ".join(reasons)
        logger.warning(f"🔴 DriftMonitor CIRCUIT BREAK: {reason_str}")

        try:
            self.engine.set_state(self.STATE_PAPER_ONLY, reason=f"DriftMonitor: {reason_str}")
        except Exception as e:
            logger.error(f"DriftMonitor: could not set engine state: {e}")

        if self.on_circuit_break:
            try:
                self.on_circuit_break(reason_str)
            except Exception:
                pass

    def _trigger_auto_resume(self):
        """Auto-resume to LIVE after N consecutive clean windows."""
        self._circuit_broken = False
        self._clean_windows  = 0

        logger.info(
            f"🟢 DriftMonitor AUTO-RESUME: "
            f"{AUTO_RESUME_CLEAN_WINDOWS} consecutive clean windows — "
            f"requesting LIVE state"
        )

        try:
            self.engine.set_state(self.STATE_LIVE, reason="DriftMonitor: auto-resume after clean windows")
        except Exception as e:
            logger.error(f"DriftMonitor: auto-resume failed: {e}")

        if self.on_circuit_resume:
            try:
                self.on_circuit_resume()
            except Exception:
                pass

    # ── Status API ───────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        """Return current drift monitor status dict."""
        return {
            "running":          self._running,
            "circuit_broken":   self._circuit_broken,
            "clean_windows":    self._clean_windows,
            "engine_state":     getattr(self.engine, "state", "unknown"),
            "last_hmm_state":   self._last_hmm_state,
            "concept_drift":    self.concept_drift.compute(),
            "infra_drift":      self.infra_drift.compute(),
        }

    def get_recent_drift_log(self, n: int = 10) -> list[dict]:
        """Return last n entries from the drift log."""
        try:
            with open(DRIFT_LOG_FILE) as f:
                lines = f.readlines()
            recent = [json.loads(l) for l in lines[-n:] if l.strip()]
            return recent
        except Exception:
            return []
