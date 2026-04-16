"""
telemetry/bridge.py  — AlphaYantra v9
──────────────────────────────────────────────────────────────
Low-Latency Telemetry Bridge

Decouples the trading engine's internal state from the web dashboard.
The trading loop dumps state into a bounded deque (microseconds);
a background asyncio task reads and broadcasts via WebSocket.

Architecture:
  Trading Thread  ──→  deque (bounded, drop-oldest)
                               │
                    asyncio broadcast task  ──→  [WS client 1]
                                              ──→  [WS client 2]

Performance guarantees:
  - Engine-side snapshot: ~10-50μs (dict construction + rounding)
  - deque.append: O(1), thread-safe in CPython (GIL)
  - Broadcast is fully async — never blocks the trading loop
  - Client backpressure: slow clients are disconnected, not queued

Usage:
    bridge = TelemetryBridge(engine, vol_cnn, drift_monitor, risk_manager)
    bridge.start()      # starts snapshot thread
    ...
    bridge.stop()       # graceful shutdown
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from datetime import datetime
from typing import Optional, Any, TYPE_CHECKING
from zoneinfo import ZoneInfo

from loguru import logger

if TYPE_CHECKING:
    from options.options_engine import ExecutionEngine
    from options.volatility_cnn import VolatilityCNNInference
    from monitor.drift_monitor import DriftMonitor
    from risk.manager import RiskManager

IST = ZoneInfo("Asia/Kolkata")

# ── Configuration ────────────────────────────────────────────────────────────
SNAPSHOT_HZ          = 10       # snapshots per second
SNAPSHOT_INTERVAL    = 1.0 / SNAPSHOT_HZ
BUFFER_MAX_SIZE      = 30      # keep last 3 seconds of snapshots
WS_SEND_TIMEOUT      = 2.0     # seconds — disconnect slow clients


class TelemetryBridge:
    """
    Asynchronous telemetry broadcaster.

    Collects engine state snapshots at SNAPSHOT_HZ and broadcasts
    to all connected WebSocket clients. The snapshot thread is a
    low-priority daemon that never interferes with the trading loop.
    """

    def __init__(
        self,
        engine:         Optional[ExecutionEngine]         = None,
        vol_cnn:        Optional[VolatilityCNNInference]  = None,
        drift_monitor:  Optional[DriftMonitor]            = None,
        risk_manager:   Optional[RiskManager]             = None,
    ):
        self.engine        = engine
        self._running = False
        self.vol_cnn       = vol_cnn
        self.drift_monitor = drift_monitor
        self.risk_manager  = risk_manager

        # Bounded deque — thread-safe under CPython GIL
        self._buffer: deque[dict] = deque(maxlen=BUFFER_MAX_SIZE)

        # Connected WebSocket clients (managed by the async broadcast loop)
        self._clients: set[Any] = set()
        # NOTE: asyncio.Lock MUST be created inside a running event loop,
        # so we lazily initialise it on first async access.
        self._clients_lock: Optional[asyncio.Lock] = None

        # Snapshot daemon thread — use Event for cross-thread signaling
        # Event.is_set() is atomic/memory-barrier safe, and Event.wait()
        # wakes immediately on stop() instead of sleeping the full interval.
        self._stop_event = threading.Event()  # set = stopped, clear = running
        self._stop_event.set()  # start in stopped state
        self._thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()  # guards start/stop races

        # Latest snapshot (for HTTP polling fallback)
        self._latest: dict = {}

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def _ensure_clients_lock(self):
        """Lazily create the asyncio.Lock inside the running event loop."""
        if self._clients_lock is None:
            self._clients_lock = asyncio.Lock()

    @property
    def is_running(self) -> bool:
        """Thread-safe check if bridge is collecting snapshots."""
        return not self._stop_event.is_set()

    def start(self):
        self._running = True
        """Start the background snapshot thread."""
        with self._thread_lock:
            if self.is_running:
                return
            # Join any previous thread that hasn't been cleaned up
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)
            self._stop_event.clear()  # mark as running
            self._thread = threading.Thread(
                target=self._snapshot_loop,
                daemon=True,
                name="TelemetryBridge",
            )
            self._thread.start()
            logger.info(f"TelemetryBridge started @ {SNAPSHOT_HZ} Hz")

    def stop(self):
        self._running = False
        """Stop the snapshot thread gracefully and join it."""
        with self._thread_lock:
            self._stop_event.set()  # signal thread to exit
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)
                self._thread = None
            logger.info("TelemetryBridge stopped")

    # ── Snapshot collection (runs on daemon thread) ──────────────────────────

    def _snapshot_loop(self):
        """Collect engine state at SNAPSHOT_HZ."""
        while not self._stop_event.is_set():
            try:
                snap = self._collect_snapshot()
                self._buffer.append(snap)
                self._latest = snap
            except Exception as e:
                logger.warning(f"TelemetryBridge snapshot error: {e}")
            # Event.wait returns immediately when stop() is called,
            # instead of sleeping the full interval — cleaner shutdown.
            self._stop_event.wait(timeout=SNAPSHOT_INTERVAL)

    def _collect_snapshot(self) -> dict:
        """
        Build a complete telemetry payload from all engine subsystems.

        Each subsystem is read independently — if one fails, the others
        still populate. This prevents a single module crash from breaking
        the entire telemetry feed.
        """
        payload: dict = {
            "type":      "telemetry",
            "timestamp": datetime.now(IST).isoformat(),
            "seq":       int(time.monotonic() * 1000),  # monotonic ms for ordering
        }

        # ── Engine state ─────────────────────────────────────────────────
        if self.engine is not None:
            try:
                payload["engine"] = self.engine.get_live_state()
            except Exception as e:
                payload["engine"] = {"error": str(e)}
        else:
            payload["engine"] = self._mock_engine_state()

        # ── Volatility CNN ───────────────────────────────────────────────
        if self.vol_cnn is not None:
            try:
                # Use public interface — avoid accessing private _loaded
                loaded = getattr(self.vol_cnn, 'is_loaded', None)
                if loaded is None:
                    loaded = bool(getattr(self.vol_cnn, '_loaded', False))
                else:
                    loaded = bool(loaded() if callable(loaded) else loaded)
                payload["vol_cnn"] = {"loaded": loaded}
            except Exception as e:
                logger.debug(f"vol_cnn snapshot error: {e}")
                payload["vol_cnn"] = {"loaded": False}
        else:
            payload["vol_cnn"] = {"loaded": False}

        # ── Drift Monitor ────────────────────────────────────────────────
        if self.drift_monitor is not None:
            try:
                payload["drift"] = self.drift_monitor.get_status()
            except Exception as e:
                logger.debug(f"drift snapshot error: {e}")
                payload["drift"] = {"running": False, "circuit_broken": False}
        else:
            payload["drift"] = {"running": False, "circuit_broken": False}

        # ── Risk Manager ─────────────────────────────────────────────────
        if self.risk_manager is not None:
            try:
                payload["risk"] = self.risk_manager.get_status()
            except Exception as e:
                logger.debug(f"risk snapshot error: {e}")
                payload["risk"] = {}
        else:
            payload["risk"] = {}

        return payload

    def _mock_engine_state(self) -> dict:
        """Fallback state when no engine is attached (for UI development)."""
        return {
            "timestamp":     datetime.now(IST).isoformat(),
            "engine_state":  "PAPER_ONLY",
            "symbol":        "NIFTY",
            "portfolio": {
                "n_positions": 0, "net_delta": 0, "net_gamma": 0,
                "net_vega": 0, "net_theta": 0, "total_premium": 0,
                "total_pnl": 0, "positions": [],
            },
            "greeks_limits": {
                "net_delta": 0, "max_net_delta": 50,
                "delta_headroom": 50,
                "net_gamma": 0, "max_net_gamma": 5,
                "net_vega": 0, "max_net_vega": 200,
                "vega_headroom": 200,
            },
            "sniper": {
                "orders_placed": 0, "orders_filled": 0,
                "orders_paper": 0, "fill_rate": 0,
                "state": "PAPER_ONLY",
                "peg_ratio": 0.30, "max_spread_pct": 2.0,
                "min_oi": 500,
            },
            "cvar": {
                "portfolio_equity": 1_000_000,
                "max_risk_pct": 0.02,
            },
        }

    # ── WebSocket client management ──────────────────────────────────────────

    async def register(self, ws) -> None:
        """Register a new WebSocket client (async-lock protected)."""
        self._ensure_clients_lock()
        async with self._clients_lock:
            self._clients.add(ws)
            count = len(self._clients)
        logger.info(f"Telemetry client connected ({count} total)")

    async def unregister(self, ws) -> None:
        """Remove a disconnected WebSocket client (async-lock protected)."""
        self._ensure_clients_lock()
        async with self._clients_lock:
            self._clients.discard(ws)
            count = len(self._clients)
        logger.info(f"Telemetry client disconnected ({count} total)")

    async def broadcast_loop(self) -> None:
        """
        Async broadcast loop — runs as an asyncio task.
        Reads from the deque buffer and sends to all connected clients.
        Capped at SNAPSHOT_HZ to prevent overwhelming the browser.
        """
        self._ensure_clients_lock()
        last_seq = 0
        while self._running:
            await asyncio.sleep(SNAPSHOT_INTERVAL)

            if not self._buffer:
                continue

            # Get latest snapshot (skip if same as last sent)
            snap = self._buffer[-1]
            seq = snap.get("seq", 0)
            if seq <= last_seq:
                continue
            last_seq = seq

            # Take a snapshot of clients under lock
            async with self._clients_lock:
                if not self._clients:
                    continue
                clients_snapshot = list(self._clients)

            # Serialise once for all clients
            try:
                message = json.dumps(snap, default=str)
            except Exception as e:
                logger.debug(f"Telemetry JSON serialisation error: {e}")
                continue

            # Send to all clients, disconnect slow ones
            stale = set()
            for ws in clients_snapshot:
                try:
                    await asyncio.wait_for(
                        ws.send_text(message),
                        timeout=WS_SEND_TIMEOUT,
                    )
                except Exception:
                    stale.add(ws)

            if stale:
                async with self._clients_lock:
                    for ws in stale:
                        self._clients.discard(ws)
                for ws in stale:
                    try:
                        await ws.close()
                    except Exception:
                        pass

    @property
    def latest_snapshot(self) -> dict:
        """Return the most recent snapshot (for HTTP polling fallback)."""
        return self._latest

    def get_stats(self) -> dict:
        """Diagnostic info about the bridge itself."""
        return {
            "running":       self._running,
            "buffer_size":   len(self._buffer),
            "buffer_max":    BUFFER_MAX_SIZE,
            "clients":       len(self._clients),
            "snapshot_hz":   SNAPSHOT_HZ,
        }
