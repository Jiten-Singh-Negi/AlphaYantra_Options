"""
feed/live_feed.py  — v9 (15-min candles + WebSocket feed integration)
──────────────────────────────────────────────────────────────────────
Upgrades from v4:
  ✅ CandleBuilder upgraded to 15-MINUTE bars (closes at :00, :15, :30, :45)
  ✅ LiveFeed accepts an optional BaseOptionsFeed (WebSocket); when provided,
     its bar_close events are forwarded into CandleBuilder so all downstream
     consumers (ML engine, terminal) see a unified 15-min OHLCV stream.
  ✅ on_bar_close callback fired whenever a 15-min bar closes (both paths)
  ✅ All tick buffers bounded deque(maxlen=N) — zero unbounded growth
  ✅ NSE rate limiting: 600ms between symbols + exponential backoff on 429
  ✅ Rotating User-Agent pool to avoid IP-level blocks
  ✅ Cookie refresh every 4 minutes (NSE sessions expire ~5 min)
  ✅ Quotes pushed into shared Queue so DPG terminal reads from RAM (no HTTP)

Data flow:
  Option A (WebSocket broker):  BaseOptionsFeed → on_bar_close → CandleBuilder
  Option B (NSE polling):       QuoteFetcher.get() every 5s → CandleBuilder
  Both paths: CandleBuilder → tick_queue + callbacks
"""

import json
import time
import threading
import requests
import random
import pandas as pd
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo
from collections import defaultdict, deque
from loguru import logger
from typing import Optional, Callable
from queue import Queue

IST = ZoneInfo("Asia/Kolkata")

MARKET_OPEN  = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)
PRE_OPEN     = dtime(9, 0)

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
]

NSE_INDEX_URL = "https://www.nseindia.com/api/allIndices"
NSE_QUOTE_URL = "https://www.nseindia.com/api/quote-equity?symbol={symbol}"

MAX_TICKS_PER_SYMBOL = 5_000
MAX_CANDLES          = 200    # 200 × 15-min bars = ~50 trading days
MAX_QUEUE_SIZE       = 1_000

DEFAULT_WATCHLIST = [
    "NIFTY", "BANKNIFTY", "FINNIFTY",
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "SBIN", "AXISBANK", "BAJFINANCE", "TATAMOTORS", "WIPRO",
]


def is_market_open() -> bool:
    now = datetime.now(IST).time()
    return datetime.now(IST).weekday() < 5 and MARKET_OPEN <= now <= MARKET_CLOSE


def is_pre_open() -> bool:
    now = datetime.now(IST).time()
    return PRE_OPEN <= now < MARKET_OPEN


def seconds_to_open() -> int:
    now    = datetime.now(IST)
    open_t = now.replace(hour=9, minute=15, second=0, microsecond=0)
    return max(0, int((open_t - now).total_seconds()))


# ── NSE Session with backoff + UA rotation ──────────────────────────────────

class NSESession:
    REFRESH_INTERVAL = 240  # 4 min

    def __init__(self):
        self.session       = requests.Session()
        self._last_refresh = 0.0
        self._last_req_ts  = 0.0
        self._backoff      = 1.0
        self._refresh()

    def _refresh(self):
        ua = random.choice(_USER_AGENTS)
        self.session.headers.update({
            "User-Agent":      ua,
            "Accept":          "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Referer":         "https://www.nseindia.com/",
        })
        try:
            self.session.get("https://www.nseindia.com", timeout=8)
            self._last_refresh = time.time()
            self._backoff      = 1.0
        except Exception as e:
            logger.debug(f"NSE session refresh: {e}")

    def _rate_gate(self):
        elapsed = time.time() - self._last_req_ts
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        self._last_req_ts = time.time()

    def get(self, url: str, timeout: int = 8) -> Optional[dict]:
        if time.time() - self._last_refresh > self.REFRESH_INTERVAL:
            self._refresh()
        self._rate_gate()
        for attempt in range(3):
            try:
                r = self.session.get(url, timeout=timeout)
                if r.status_code == 200:
                    self._backoff = max(1.0, self._backoff * 0.5)
                    return r.json()
                elif r.status_code == 401:
                    self._refresh()
                elif r.status_code == 429:
                    wait = self._backoff * (2 ** attempt)
                    self._backoff = min(60.0, self._backoff * 2)
                    logger.warning(f"NSE 429 — waiting {wait:.0f}s")
                    time.sleep(wait)
                else:
                    return None
            except requests.Timeout:
                time.sleep(1.0 * (attempt + 1))
            except Exception as e:
                logger.debug(f"NSE GET error: {e}")
                return None
        return None


class QuoteFetcher:
    def __init__(self):
        self.nse = NSESession()

    def get_index_quote(self, index: str = "NIFTY 50") -> Optional[dict]:
        data = self.nse.get(NSE_INDEX_URL)
        if not data:
            return None
        for item in data.get("data", []):
            if item.get("index", "").upper() == index.upper():
                return {
                    "symbol":     index,
                    "ltp":        item.get("last", 0),
                    "change":     item.get("variation", 0),
                    "change_pct": item.get("percentChange", 0),
                    "open":       item.get("open", 0),
                    "high":       item.get("high", 0),
                    "low":        item.get("low", 0),
                    "prev_close": item.get("previousClose", 0),
                    "timestamp":  datetime.now(IST).isoformat(),
                }
        return None

    def get_stock_quote(self, symbol: str) -> Optional[dict]:
        data = self.nse.get(NSE_QUOTE_URL.format(symbol=symbol))
        if not data:
            return None
        pi = data.get("priceInfo", {})
        return {
            "symbol":     symbol,
            "ltp":        pi.get("lastPrice", 0),
            "change":     pi.get("change", 0),
            "change_pct": pi.get("pChange", 0),
            "open":       pi.get("open", 0),
            "high":       pi.get("high", 0),
            "low":        pi.get("low", 0),
            "prev_close": pi.get("previousClose", 0),
            "volume":     (data.get("marketDeptOrderBook") or {})
                          .get("tradeInfo", {}).get("totalTradedVolume", 0),
            "timestamp":  datetime.now(IST).isoformat(),
        }

    def get_all_indices(self) -> list:
        data = self.nse.get(NSE_INDEX_URL)
        if not data:
            return []
        return [
            {"index": d.get("index"), "ltp": d.get("last", 0),
             "change_pct": d.get("percentChange", 0)}
            for d in data.get("data", []) if d.get("index")
        ]


# ═══════════════════════════════════════════════════════════════════════════════
# 15-MINUTE CANDLE BUILDER  (v9 upgrade — was 1-minute)
# ═══════════════════════════════════════════════════════════════════════════════

class CandleBuilder:
    """
    Builds 15-minute OHLCV candles from streaming price ticks.

    v9 upgrade (was 1-minute):
      Bars close at :00, :15, :30, :45 of every trading hour.
      Slot index = floor((hour*60 + minute) / 15)

    Both the NSE polling path (LiveFeed) and the WebSocket path
    (BaseOptionsFeed on_bar_close) feed into this builder — so the
    ML engine and terminal always see the same candle structure
    regardless of which data source is active.
    """

    INTERVAL = 15   # minutes per bar

    def __init__(
        self,
        symbol:       str,
        max_candles:  int              = MAX_CANDLES,
        on_bar_close: Optional[Callable] = None,
    ):
        self.symbol        = symbol
        self.max_candles   = max_candles
        self.on_bar_close  = on_bar_close   # callback(closed_bar_dict)
        self.candles       : deque = deque(maxlen=max_candles)
        self._current      : Optional[dict] = None
        self._current_slot : Optional[int]  = None

    # ── slot helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _slot(now: datetime) -> int:
        """Floor the current time to a 15-min slot index."""
        return (now.hour * 60 + now.minute) // CandleBuilder.INTERVAL

    @staticmethod
    def _slot_open_time(slot: int, ref: datetime) -> datetime:
        """Wall-clock open time for a given slot on ref's date."""
        total_min = slot * CandleBuilder.INTERVAL
        return ref.replace(
            hour=total_min // 60,
            minute=total_min % 60,
            second=0, microsecond=0,
        )

    # ── public API ────────────────────────────────────────────────────────────

    def add_tick(
        self,
        price:  float,
        volume: int              = 0,
        ts:     Optional[datetime] = None,
    ) -> Optional[dict]:
        """
        Add a price tick. Returns the *closed* bar dict when a new
        15-min slot starts (caller can react immediately), else None.
        """
        now  = ts or datetime.now(IST)
        slot = self._slot(now)
        closed_bar = None

        if self._current_slot != slot:
            # ── Close previous bar ──────────────────────────────────────────
            if self._current is not None:
                self.candles.append(dict(self._current))
                closed_bar = dict(self._current)
                if self.on_bar_close:
                    try:
                        self.on_bar_close(closed_bar)
                    except Exception as e:
                        logger.error(f"CandleBuilder on_bar_close [{self.symbol}]: {e}")

            # ── Open new bar ────────────────────────────────────────────────
            open_time = self._slot_open_time(slot, now)
            self._current = {
                "datetime": open_time,
                "symbol":  self.symbol,
                "Open":  price,
                "High":  price,
                "Low":   price,
                "Close": price,
                "Volume": volume,
            }
            self._current_slot = slot

        else:
            # ── Update current bar ──────────────────────────────────────────
            self._current["High"]   = max(self._current["High"], price)
            self._current["Low"]    = min(self._current["Low"],  price)
            self._current["Close"]  = price
            self._current["Volume"] += volume

        return closed_bar

    def add_bar(self, bar: dict) -> None:
        """
        Ingest a pre-built 15-min bar dict from BaseOptionsFeed.on_bar_close.

        Merges into the current slot if same slot, or appends as a new bar.
        Expected keys: datetime/Date, Open, High, Low, Close, Volume, symbol.
        """
        ts = bar.get("datetime") or bar.get("Date")
        if isinstance(ts, str):
            try:
                ts = datetime.fromisoformat(ts)
            except Exception:
                ts = datetime.now(IST)
        elif not isinstance(ts, datetime):
            ts = datetime.now(IST)

        ltp = float(bar.get("Close", bar.get("ltp", 0)) or 0)
        vol = int(bar.get("Volume", 0) or 0)

        # Use tick logic to handle slot transitions
        self.add_tick(ltp, vol, ts=ts)

        # Propagate exact OHLCV into current bar (more accurate than just LTP)
        if self._current:
            self._current["High"]  = max(self._current["High"],  float(bar.get("High", ltp)))
            self._current["Low"]   = min(self._current["Low"],   float(bar.get("Low",  ltp)))
            self._current["Volume"] = int(bar.get("Volume", self._current["Volume"]))

    def get_dataframe(self) -> pd.DataFrame:
        """Return all closed 15-min bars + in-progress bar as a DataFrame."""
        candles = list(self.candles)
        if self._current:
            candles.append(dict(self._current))
        if not candles:
            return pd.DataFrame()
        df = pd.DataFrame(candles)
        df["Date"]   = pd.to_datetime(df["datetime"])
        df["Ticker"] = self.symbol
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col not in df.columns:
                df[col] = 0.0
        return df[["Date", "Open", "High", "Low", "Close", "Volume", "Ticker"]].copy()

    @property
    def latest_price(self) -> Optional[float]:
        if self._current:
            return self._current["Close"]
        if self.candles:
            return self.candles[-1]["Close"]
        return None

    @property
    def n_closed_bars(self) -> int:
        """Number of completed (closed) 15-min bars."""
        return len(self.candles)

    @property
    def bar_interval_minutes(self) -> int:
        return self.INTERVAL


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE FEED (unified NSE polling + optional WebSocket integration)
# ═══════════════════════════════════════════════════════════════════════════════

class LiveFeed:
    """
    Unified data feed — polls NSE AND/OR integrates a WebSocket broker feed.

    v9 upgrade:
      - Accepts an optional `ws_feed` (BaseOptionsFeed instance).
      - When ws_feed is provided, its bar_close events are wired into
        CandleBuilder.add_bar() so the 15-min candle stream is unified
        regardless of data source.
      - NSE polling continues as a fallback for equity stock quotes which the
        options WebSocket does NOT provide.

    All data goes into:
      self.latest_quotes   — plain dict (bounded by watchlist size)
      self.tick_history    — bounded deque per symbol
      self.tick_queue      — Queue(maxsize=MAX_QUEUE_SIZE) for DPG terminal
    """

    def __init__(
        self,
        watchlist:     list            = DEFAULT_WATCHLIST,
        poll_interval: int             = 5,
        tick_queue:    Optional[Queue] = None,
        ws_feed        = None,           # optional BaseOptionsFeed instance (v9)
        on_bar_close:  Optional[Callable] = None,  # called on every 15-min close
    ):
        self.watchlist      = list(watchlist)
        self.poll_interval  = poll_interval
        self.tick_queue     = tick_queue or Queue(maxsize=MAX_QUEUE_SIZE)
        self.ws_feed        = ws_feed
        self._on_bar_close  = on_bar_close
        self.fetcher        = QuoteFetcher()

        # One 15-min CandleBuilder per symbol
        self.candle_builders: dict[str, CandleBuilder] = {
            s: CandleBuilder(s, on_bar_close=self._make_bar_callback(s))
            for s in self.watchlist
        }

        self.latest_quotes : dict = {}
        self.tick_history  : dict = {
            s: deque(maxlen=MAX_TICKS_PER_SYMBOL) for s in self.watchlist
        }
        self._callbacks : dict = defaultdict(list)
        self._running   = False
        self._thread    : Optional[threading.Thread] = None

        # ── Wire WebSocket feed bar_close → CandleBuilder (v9) ──────────────
        if self.ws_feed is not None:
            self._wire_ws_feed()

    def _make_bar_callback(self, symbol: str) -> Callable:
        """Return a bar-close callback for a specific symbol."""
        def _cb(bar: dict):
            # Forward to user-level on_bar_close
            if self._on_bar_close:
                try:
                    self._on_bar_close(bar)
                except Exception as e:
                    logger.error(f"LiveFeed on_bar_close [{symbol}]: {e}")
            # Push bar into queue with type tag
            try:
                self.tick_queue.put_nowait({"symbol": symbol, "bar": bar, "type": "bar_15m"})
            except Exception:
                pass   # queue full — terminal too slow
        return _cb

    def _wire_ws_feed(self):
        """
        Attach a wrapper around ws_feed.on_bar_close that routes
        each closed bar into the corresponding CandleBuilder.
        """
        original_cb = getattr(self.ws_feed, "on_bar_close", None)

        def _ws_bar_handler(bar: dict):
            sym = (bar.get("symbol") or "").upper()
            if sym in self.candle_builders:
                self.candle_builders[sym].add_bar(bar)
            # Preserve any existing callback
            if original_cb and original_cb is not _ws_bar_handler:
                try:
                    original_cb(bar)
                except Exception:
                    pass

        self.ws_feed.on_bar_close = _ws_bar_handler
        logger.info(
            f"LiveFeed: WebSocket feed wired → 15-min CandleBuilder  "
            f"(symbols: {self.watchlist})"
        )

    # ── Subscription API ─────────────────────────────────────────────────────

    def subscribe(self, symbol: str, callback: Callable):
        self._callbacks[symbol].append(callback)

    def subscribe_all(self, callback: Callable):
        self._callbacks["*"].append(callback)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._run_loop, daemon=True, name="LiveFeed"
        )
        self._thread.start()

        # Also start the WebSocket feed if provided
        if self.ws_feed and not getattr(self.ws_feed, "_running", False):
            self.ws_feed.start()

        logger.info(
            f"LiveFeed v9 started — {len(self.watchlist)} symbols  "
            f"poll={self.poll_interval}s  bars=15min  "
            f"ws={'yes' if self.ws_feed else 'no (NSE polling only)'}"
        )

    def stop(self):
        self._running = False
        if self.ws_feed:
            try:
                self.ws_feed.stop()
            except Exception:
                pass

    # ── Data access ───────────────────────────────────────────────────────────

    def get_quote(self, symbol: str) -> Optional[dict]:
        return self.latest_quotes.get(symbol)

    def get_candles(self, symbol: str) -> pd.DataFrame:
        """Return 15-min OHLCV DataFrame for a symbol."""
        cb = self.candle_builders.get(symbol)
        return cb.get_dataframe() if cb else pd.DataFrame()

    def get_latest_price(self, symbol: str) -> Optional[float]:
        cb = self.candle_builders.get(symbol)
        return cb.latest_price if cb else None

    def get_bar_count(self, symbol: str) -> int:
        """Number of completed 15-min bars for a symbol."""
        cb = self.candle_builders.get(symbol)
        return cb.n_closed_bars if cb else 0

    # ── NSE polling loop ──────────────────────────────────────────────────────

    def _run_loop(self):
        index_map = {
            "NIFTY":     "NIFTY 50",
            "BANKNIFTY": "NIFTY BANK",
            "FINNIFTY":  "NIFTY FIN SERVICE",
        }
        while self._running:
            if not is_market_open():
                wait = seconds_to_open()
                time.sleep(min(max(wait, 15), 300))
                continue

            for symbol in self.watchlist:
                if not self._running:
                    break
                try:
                    quote = (self.fetcher.get_index_quote(index_map[symbol])
                             if symbol in index_map
                             else self.fetcher.get_stock_quote(symbol))

                    if quote:
                        self.latest_quotes[symbol] = quote
                        ltp = float(quote.get("ltp", 0) or 0)
                        if ltp > 0:
                            self.tick_history[symbol].append(
                                {"ts": datetime.now(IST).isoformat(), "price": ltp}
                            )
                            # Feed into 15-min CandleBuilder
                            self.candle_builders[symbol].add_tick(ltp)

                        # Non-blocking push to queue — drop if full
                        try:
                            self.tick_queue.put_nowait(
                                {"symbol": symbol, "quote": quote, "type": "quote"}
                            )
                        except Exception:
                            pass   # DPG terminal too slow; skip

                        # Symbol and wildcard callbacks
                        for cb in self._callbacks.get(symbol, []):
                            try:
                                cb(quote)
                            except Exception as e:
                                logger.error(f"Callback error [{symbol}]: {e}")
                        for cb in self._callbacks.get("*", []):
                            try:
                                cb(quote)
                            except Exception as e:
                                logger.error(f"Callback error [*]: {e}")

                except Exception as e:
                    logger.debug(f"Quote error ({symbol}): {e}")

                time.sleep(0.6)   # 600ms rate limit between symbols

            time.sleep(self.poll_interval)

    # ── WebSocket bridge (async) ───────────────────────────────────────────────

    async def start_ws_server(self, host: str = "0.0.0.0", port: int = 8765):
        import asyncio
        import websockets
        logger.info(f"WebSocket bridge: ws://{host}:{port}")

        async def _handler(ws):
            try:
                while True:
                    await ws.send(json.dumps({
                        "type":        "quotes",
                        "timestamp":   datetime.now(IST).isoformat(),
                        "market_open": is_market_open(),
                        "quotes":      self.latest_quotes,
                    }))
                    await asyncio.sleep(2)
            except websockets.exceptions.ConnectionClosed:
                pass

        async with websockets.serve(_handler, host, port):
            import asyncio
            await asyncio.Future()
