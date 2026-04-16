"""
feed/websocket_feed.py  — AlphaYantra v9
──────────────────────────────────────────────────────────────────
WebSocket-based live data feed with an Abstract Base Class design.

Architecture Decision (Lead Quant):
  Broker APIs in India (Shoonya, Dhan, Zerodha) are notoriously unstable.
  We build a BaseOptionsFeed interface. ShoonyaFeed / DhanFeed inherit it,
  handle the messy API-specific logic, and push standardised OptionTick
  dicts into the same tick_queue used by the legacy LiveFeed.
  Swapping brokers = changing 1 import line.

OptionTick schema (standardised across all brokers):
  {
    "symbol":   str,          # "NIFTY" / "BANKNIFTY" / "FINNIFTY"
    "strike":   float,        # 22000.0
    "expiry":   str,          # "27-Mar-2025"
    "opt_type": str,          # "CE" or "PE"
    "ltp":      float,        # last traded price
    "bid":      float,
    "ask":      float,
    "oi":       int,          # open interest
    "volume":   int,
    "iv":       float,        # implied volatility (0–1 decimal)
    "timestamp":str,          # ISO-8601 IST
    "bar_15m":  dict | None,  # closed 15-min OHLCV bar, or None if intrabar
  }

Bar15MinBuilder:
  Aggregates intrabar ticks into closed 15-minute OHLCV bars.
  A new bar closes at :00, :15, :30, :45 of each hour (trading time).
  On close, injects the bar dict into the tick with bar_15m set.
"""

from __future__ import annotations

import abc
import json
import threading
import time
from collections import deque
from datetime import datetime, time as dtime
from queue import Queue
from typing import Callable, Optional

import pandas as pd
from loguru import logger
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

MARKET_OPEN  = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)

# ── NSE-updated lot sizes — single source of truth is options.chain ───────────
try:
    from options.chain import CONTRACT_MULTIPLIERS
except ImportError:
    # Fallback if chain.py is unavailable (unlikely but safe)
    CONTRACT_MULTIPLIERS: dict[str, int] = {
        "NIFTY":     25,
        "BANKNIFTY": 15,
        "FINNIFTY":  25,
        "MIDCPNIFTY": 75,
    }


def get_lot_size(symbol: str) -> int:
    """Return the correct SEBI-mandated lot size for the given index."""
    return CONTRACT_MULTIPLIERS.get(symbol.upper(), 25)


# ── Type alias ───────────────────────────────────────────────────────────────
OptionTick = dict   # typed via the schema in module docstring


# ═══════════════════════════════════════════════════════════════════════════════
# 15-MINUTE BAR BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

class Bar15MinBuilder:
    """
    Aggregates raw price ticks into 15-minute OHLCV bars.

    A bar closes when the trading minute crosses one of the 15-min
    boundaries (:00, :15, :30, :45). Closed bars are stored in a
    bounded deque and optionally forwarded to a callback.
    """

    INTERVAL_MINUTES = 15

    def __init__(self, symbol: str, max_bars: int = 200):
        self.symbol       = symbol
        self.max_bars     = max_bars
        self.bars: deque  = deque(maxlen=max_bars)
        self._current: Optional[dict] = None
        self._current_slot: Optional[int] = None   # floor(minute / 15)

    # ── slot helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _slot(now: datetime) -> int:
        """Return the 15-min slot index for the given datetime."""
        return (now.hour * 60 + now.minute) // Bar15MinBuilder.INTERVAL_MINUTES

    @staticmethod
    def _slot_open_time(slot: int) -> datetime:
        """Reconstruct the wall-clock open time for a slot on today's date."""
        total_minute = slot * Bar15MinBuilder.INTERVAL_MINUTES
        now = datetime.now(IST)
        return now.replace(
            hour=total_minute // 60,
            minute=total_minute % 60,
            second=0, microsecond=0,
        )

    # ── public API ──────────────────────────────────────────────────────────

    def add_tick(self, price: float, volume: int = 0, ts: Optional[datetime] = None) -> Optional[dict]:
        """
        Add a tick. Returns the *closed* bar dict if this tick closes a bar,
        otherwise returns None.
        """
        now  = ts or datetime.now(IST)
        slot = self._slot(now)
        closed_bar = None

        if self._current_slot != slot:
            # New 15-min slot → close old bar (if any)
            if self._current is not None:
                self.bars.append(dict(self._current))
                closed_bar = dict(self._current)

            # Open new bar
            slot_time = self._slot_open_time(slot)
            self._current = {
                "datetime": slot_time.isoformat(),
                "symbol":   self.symbol,
                "Open":     price,
                "High":     price,
                "Low":      price,
                "Close":    price,
                "Volume":   volume,
            }
            self._current_slot = slot

        else:
            # Same slot — update OHLCV
            self._current["High"]   = max(self._current["High"], price)
            self._current["Low"]    = min(self._current["Low"],  price)
            self._current["Close"]  = price
            self._current["Volume"] += volume

        return closed_bar

    def get_dataframe(self) -> pd.DataFrame:
        """Return all closed bars (plus the in-progress bar) as a DataFrame."""
        bars = list(self.bars)
        if self._current:
            bars.append(dict(self._current))
        if not bars:
            return pd.DataFrame()
        df = pd.DataFrame(bars)
        df["Date"] = pd.to_datetime(df["datetime"])
        return df[["Date", "Open", "High", "Low", "Close", "Volume", "symbol"]].copy()

    @property
    def latest_close(self) -> Optional[float]:
        if self._current:
            return self._current["Close"]
        if self.bars:
            return self.bars[-1]["Close"]
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# ABSTRACT BASE CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class BaseOptionsFeed(abc.ABC):
    """
    Abstract interface for all broker WebSocket data feeds.

    Concrete implementations (ShoonyaFeed, DhanFeed, ZerodhaFeed):
      1. Connect to the broker's WebSocket endpoint.
      2. Parse broker-specific tick payloads.
      3. Normalise every tick to the standard OptionTick schema.
      4. Push into self.tick_queue — NEVER call put() elsewhere.

    The rest of the system (options_engine, drift_monitor, terminal)
    reads ONLY from this queue — broker-agnostic.
    """

    def __init__(
        self,
        symbols:       list[str]           = None,
        tick_queue:    Optional[Queue]      = None,
        on_bar_close:  Optional[Callable]  = None,   # callback(bar_dict)
        max_queue:     int                  = 2_000,
    ):
        self.symbols      = [s.upper() for s in (symbols or ["NIFTY", "BANKNIFTY"])]
        self.tick_queue   = tick_queue or Queue(maxsize=max_queue)
        self.on_bar_close = on_bar_close
        self._running     = False
        self._thread: Optional[threading.Thread] = None

        # One 15-min bar builder per symbol
        self.bar_builders: dict[str, Bar15MinBuilder] = {
            s: Bar15MinBuilder(s) for s in self.symbols
        }
        # Summary stats
        self._tick_count   = 0
        self._bar_count    = 0
        self._last_tick_ts: Optional[str] = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        """Start the WebSocket feed on a daemon thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True,
            name=f"{self.__class__.__name__}Thread",
        )
        self._thread.start()
        logger.info(f"{self.__class__.__name__} started — symbols: {self.symbols}")

    def stop(self):
        self._running = False
        self._on_stop()
        logger.info(f"{self.__class__.__name__} stopped")

    # ── Abstract methods (broker-specific implementations) ───────────────────

    @abc.abstractmethod
    def _run_loop(self):
        """Main loop: connect WS, subscribe, dispatch _on_raw_tick() for each tick."""
        ...

    @abc.abstractmethod
    def _on_stop(self):
        """Broker-specific cleanup (close WS connection, etc.)"""
        ...

    # ── Shared infrastructure — called by concrete implementations ───────────

    def _on_option_tick(self, tick: OptionTick):
        """
        Called by concrete classes after they normalise a broker tick.
        Handles bar building, queue push, and stats.
        """
        symbol = tick.get("symbol", "")
        ltp    = float(tick.get("ltp", 0) or 0)

        # 15-min bar builder
        bar = None
        if symbol in self.bar_builders and ltp > 0:
            volume  = int(tick.get("volume", 0) or 0)
            ts_str  = tick.get("timestamp", "")
            ts      = datetime.fromisoformat(ts_str) if ts_str else datetime.now(IST)
            bar     = self.bar_builders[symbol].add_tick(ltp, volume, ts)
            if bar:
                self._bar_count += 1
                tick["bar_15m"] = bar
                if self.on_bar_close:
                    try:
                        self.on_bar_close(bar)
                    except Exception as e:
                        logger.error(f"on_bar_close callback error: {e}")
            else:
                tick["bar_15m"] = None

        # Stats
        self._tick_count += 1
        self._last_tick_ts = tick.get("timestamp")

        # Non-blocking queue push (drop if full)
        try:
            self.tick_queue.put_nowait(tick)
        except Exception:
            pass   # queue full — downstream is too slow; drop tick

    def get_status(self) -> dict:
        return {
            "feed_class":    self.__class__.__name__,
            "running":       self._running,
            "symbols":       self.symbols,
            "tick_count":    self._tick_count,
            "bar_count":     self._bar_count,
            "last_tick_ts":  self._last_tick_ts,
        }

    def get_bars(self, symbol: str) -> pd.DataFrame:
        """Return closed + inprogress 15-min bars for a symbol."""
        bb = self.bar_builders.get(symbol.upper())
        return bb.get_dataframe() if bb else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# SHOONYA FEED (Reference Implementation)
# ═══════════════════════════════════════════════════════════════════════════════

class ShoonyaFeed(BaseOptionsFeed):
    """
    Shoonya (Finvasia) WebSocket feed → standard OptionTick.

    Installation: pip install NorenRestApiPy
    Shoonya token format: <exchange>:<token>  e.g.  "NFO:35001"

    Usage:
        feed = ShoonyaFeed(
            user_id="USR123", password="pwd", totp_secret="TOTP_SECRET",
            api_key="api_key", vendor_code="vendor",
            symbols=["NIFTY", "BANKNIFTY"],
        )
        feed.start()
    """

    def __init__(
        self,
        user_id:      str = "",
        password:     str = "",
        totp_secret:  str = "",
        api_key:      str = "",
        vendor_code:  str = "",
        imei:         str = "algo@12345",
        symbols:      list[str] = None,
        tick_queue:   Optional[Queue] = None,
        on_bar_close: Optional[Callable] = None,
    ):
        super().__init__(symbols=symbols, tick_queue=tick_queue, on_bar_close=on_bar_close)
        self._creds = dict(
            user_id=user_id, password=password, totp_secret=totp_secret,
            api_key=api_key, vendor_code=vendor_code, imei=imei,
        )
        self._api = None
        self._subscribed_tokens: list[str] = []

    # ── Broker connection ────────────────────────────────────────────────────

    def _connect(self):
        """Authenticate with Shoonya and open WebSocket."""
        # ── Guard: skip real connection if credentials are missing ─────────
        if not self._creds.get("user_id") or not self._creds.get("api_key"):
            logger.warning("ShoonyaFeed: no credentials — running simulation mode")
            self._run_simulation()
            return

        try:
            from NorenRestApiPy.NorenApi import NorenApi  # type: ignore
            import pyotp  # type: ignore

            class _ShoonyaApi(NorenApi):
                def __init__(self_inner):
                    super().__init__(
                        host="https://api.shoonya.com/NorenWClientTP/",
                        websocket="wss://api.shoonya.com/NorenWSTP/",
                    )

            self._api = _ShoonyaApi()
            totp = pyotp.TOTP(self._creds["totp_secret"]).now()
            ret  = self._api.login(
                userid    = self._creds["user_id"],
                password  = self._creds["password"],
                twoFA     = totp,
                vendor_code = self._creds["vendor_code"],
                api_secret  = self._creds["api_key"],
                imei        = self._creds["imei"],
            )
            if ret is None or ret.get("stat") != "Ok":
                raise RuntimeError(f"Shoonya login failed: {ret}")
            logger.info("Shoonya authenticated ✓")

            # Open WebSocket
            self._api.start_websocket(
                subscribe_callback     = self._on_shoonya_tick,
                socket_open_callback   = self._on_ws_open,
                socket_close_callback  = self._on_ws_close,
                socket_error_callback  = self._on_ws_error,
            )

        except ImportError:
            logger.warning(
                "NorenRestApiPy / pyotp not installed. "
                "Install with: pip install NorenRestApiPy pyotp\n"
                "Falling back to simulation mode."
            )
            self._run_simulation()

    def _on_ws_open(self):
        logger.info("Shoonya WS opened — subscribing tokens")
        if self._subscribed_tokens and self._api:
            self._api.subscribe(self._subscribed_tokens)

    def _on_ws_close(self):
        logger.warning("Shoonya WS closed — will reconnect in 5s")

    def _on_ws_error(self, err):
        logger.error(f"Shoonya WS error: {err}")

    # ── Tick normalisation ───────────────────────────────────────────────────

    def _on_shoonya_tick(self, tick_data: dict):
        """Convert Shoonya tick format → standard OptionTick."""
        try:
            ltp     = float(tick_data.get("lp", 0) or 0)
            bid     = float(tick_data.get("bp1", 0) or 0)
            ask     = float(tick_data.get("sp1", 0) or 0)
            oi      = int(tick_data.get("oi", 0) or 0)
            volume  = int(tick_data.get("v", 0) or 0)

            # Shoonya uses combined token fields; symbol parsing is basic
            ts_str  = tick_data.get("ft", "")    # epoch seconds string
            if ts_str:
                ts = datetime.fromtimestamp(int(ts_str), tz=IST).isoformat()
            else:
                ts = datetime.now(IST).isoformat()

            # Parse symbol / strike / expiry / opt_type from token field
            # Format example: "NFO:NIFTY25MAR22000CE"
            tsym    = tick_data.get("ts", "")
            symbol, strike, expiry, opt_type = self._parse_tsym(tsym)

            std_tick: OptionTick = {
                "symbol":   symbol,
                "strike":   strike,
                "expiry":   expiry,
                "opt_type": opt_type,
                "ltp":      ltp,
                "bid":      bid,
                "ask":      ask,
                "oi":       oi,
                "volume":   volume,
                "iv":       0.0,   # computed externally
                "timestamp": ts,
            }
            self._on_option_tick(std_tick)  # delegates to base class

        except Exception as e:
            logger.debug(f"ShoonyaFeed tick parse error: {e}")

    @staticmethod
    def _parse_tsym(tsym: str) -> tuple[str, float, str, str]:
        """
        Parse Shoonya trading symbol string.
        e.g. "NIFTY25MAR22000CE" → ("NIFTY", 22000.0, "25-Mar-2025", "CE")
        Returns safe defaults on parse failure.
        """
        import re
        m = re.match(
            r"([A-Z]+)(\d{2})([A-Z]{3})(\d+)(CE|PE)$",
            tsym.upper()
        )
        if not m:
            return tsym, 0.0, "", ""

        symbol   = m.group(1)
        yy       = m.group(2)
        month    = m.group(3).capitalize()
        strike   = float(m.group(4))
        opt_type = m.group(5)
        expiry   = f"01-{month}-20{yy}"   # approximate; refine with calendar
        return symbol, strike, expiry, opt_type

    # ── Run loop ─────────────────────────────────────────────────────────────

    def _run_loop(self):
        backoff = 5
        while self._running:
            try:
                self._connect()
                backoff = 5   # reset on successful connect
                # Keep thread alive while WS is running
                while self._running:
                    time.sleep(1)
            except Exception as e:
                logger.error(f"ShoonyaFeed error: {e} — retry in {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)

    def _on_stop(self):
        if self._api:
            try:
                self._api.close_websocket()
            except Exception:
                pass

    # ── Simulation fallback (used when library not installed) ─────────────────

    def _run_simulation(self):
        """
        Generates synthetic ticks for development without a broker connection.
        Pushes realistic NIFTY option ticks every second.
        """
        import random
        logger.warning("ShoonyaFeed running in SIMULATION mode (no real data)")
        spot = 22_000.0
        t = 0
        while self._running:
            spot += random.gauss(0, 15)
            for symbol in self.symbols:
                for opt_type in ["CE", "PE"]:
                    ltp    = abs(random.gauss(150, 30))
                    spread = ltp * 0.01
                    tick: OptionTick = {
                        "symbol":    symbol,
                        "strike":    round(spot / 50) * 50,
                        "expiry":    "27-Mar-2025",
                        "opt_type":  opt_type,
                        "ltp":       round(ltp, 2),
                        "bid":       round(ltp - spread/2, 2),
                        "ask":       round(ltp + spread/2, 2),
                        "oi":        random.randint(50_000, 500_000),
                        "volume":    random.randint(100, 5000),
                        "iv":        round(random.uniform(0.12, 0.35), 4),
                        "timestamp": datetime.now(IST).isoformat(),
                        "bar_15m":   None,
                    }
                    self._on_option_tick(tick)
            t += 1
            time.sleep(1)


# ═══════════════════════════════════════════════════════════════════════════════
# DHAN FEED STUB
# ═══════════════════════════════════════════════════════════════════════════════

class DhanFeed(BaseOptionsFeed):
    """
    Dhan HQ WebSocket feed → standard OptionTick.
    Stub implementation — fill in broker-specific logic.

    Install: pip install dhanhq
    Docs:    https://dhanhq.co/docs/v2/
    """

    def __init__(
        self,
        client_id:    str = "",
        access_token: str = "",
        symbols:      list[str] = None,
        tick_queue:   Optional[Queue] = None,
        on_bar_close: Optional[Callable] = None,
    ):
        super().__init__(symbols=symbols, tick_queue=tick_queue, on_bar_close=on_bar_close)
        self._client_id    = client_id
        self._access_token = access_token

    def _run_loop(self):
        try:
            from dhanhq import marketfeed  # type: ignore
            logger.info("DhanFeed: connecting via dhanhq marketfeed")
            # Placeholder: subscribe to instruments and parse ticks
            # Refer to dhanhq docs for exact subscription format
            while self._running:
                time.sleep(1)   # replace with actual WS event loop
        except ImportError:
            logger.warning("dhanhq not installed. pip install dhanhq")
            # Fall through to simulation
            self._run_simulation_loop()

    def _on_stop(self):
        pass   # close WS connection here

    def _run_simulation_loop(self):
        """Same synthetic tick generator as ShoonyaFeed for dev use."""
        import random
        logger.warning("DhanFeed running in SIMULATION mode")
        while self._running:
            for symbol in self.symbols:
                tick: OptionTick = {
                    "symbol": symbol, "strike": 22000.0, "expiry": "27-Mar-2025",
                    "opt_type": "CE", "ltp": random.uniform(100, 200),
                    "bid": 0.0, "ask": 0.0, "oi": 100000, "volume": 1000,
                    "iv": 0.20, "timestamp": datetime.now(IST).isoformat(),
                    "bar_15m": None,
                }
                self._on_option_tick(tick)
            time.sleep(2)


# ═══════════════════════════════════════════════════════════════════════════════
# FEED FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def create_feed(
    broker:    str = "simulation",
    symbols:   list[str] = None,
    tick_queue: Optional[Queue] = None,
    on_bar_close: Optional[Callable] = None,
    **kwargs,
) -> BaseOptionsFeed:
    """
    Factory function. broker ∈ {"shoonya", "dhan", "simulation"}.

    Example:
        feed = create_feed("shoonya", symbols=["NIFTY"],
                           user_id="U123", password="p", ...)
        feed.start()
    """
    broker = broker.lower()
    common = dict(symbols=symbols, tick_queue=tick_queue, on_bar_close=on_bar_close)

    if broker == "shoonya":
        return ShoonyaFeed(**common, **kwargs)
    elif broker == "dhan":
        # Map the generic .env variables to Dhan's exact expected names
        # We drop **kwargs here to prevent unused args (like password) from crashing it
        c_id = kwargs.get("user_id")
        token = kwargs.get("api_key")
        return DhanFeed(client_id=c_id, access_token=token, **common)
    elif broker == "simulation":
        feed = ShoonyaFeed(**common)   # ShoonyaFeed falls back to simulation
        return feed
    else:
        raise ValueError(f"Unknown broker '{broker}'. Choose: shoonya, dhan, simulation")
