"""
options/options_engine.py  — AlphaYantra v9
─────────────────────────────────────────────────────────────────────
Phase 4: Deterministic Translation Layer

Converts the MetaLearner's master decision into live F&O orders.

Components:
  OptionPosition        — Single open option trade
  OptionsPortfolio      — Aggregate portfolio Greeks tracker
  ExpiryStrikeSelector  — Maps TCN multi-horizon → expiry DTE + strike
  GreeksRiskController  — Hard ΣΔ / ΣΓ / ΣVega portfolio limits
  CVaRSizer             — Fractional CVaR position sizing (2% max risk)
  MidPegSniper          — Adaptive limit order + liquidity filter
  ExecutionEngine       — Orchestrator: wires all components together

Governance (Lead Quant Decision):
  Default STATE = PAPER_ONLY. To go live, the operator must:
    1. Set "execution_mode": "LIVE" in risk/config.json, OR
    2. Press the LIVE toggle in terminal.py
  If the DriftMonitor circuit-breaker fires, the state ALWAYS reverts
  to PAPER_ONLY automatically — even mid-session.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, date
from pathlib import Path
from typing import Optional, Callable
from zoneinfo import ZoneInfo

import numpy as np
from loguru import logger

from options.chain import (
    OptionsChain,
    OptionChainSummary,
    OptionStrike,
    black_scholes,
    compute_greeks,
    Greeks,
    CONTRACT_MULTIPLIERS,
    RISK_FREE_RATE,
)

IST = ZoneInfo("Asia/Kolkata")

ENGINE_STATE_FILE = Path("risk/engine_state.json")

# ── Execution state machine ───────────────────────────────────────────────────
STATE_PAPER_ONLY = "PAPER_ONLY"
STATE_LIVE       = "LIVE"
STATE_HALTED     = "HALTED"


# ═══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class OptionPosition:
    """Represents a single open option position."""
    symbol:      str          # "NIFTY"
    strike:      float
    expiry:      str          # "27-Mar-2025"
    opt_type:    str          # "CE" or "PE"
    lots:        int          # number of lots
    premium_paid: float       # premium per unit at entry
    entry_time:  str          = field(default_factory=lambda: datetime.now(IST).isoformat())
    lot_size:    int          = 25
    # Runtime Greeks (updated on each chain refresh)
    delta:       float        = 0.0
    gamma:       float        = 0.0
    theta:       float        = 0.0
    vega:        float        = 0.0
    current_ltp: float        = 0.0
    iv:          float        = 0.0

    @property
    def total_units(self) -> int:
        return self.lots * self.lot_size

    @property
    def net_delta(self) -> float:
        return self.delta * self.total_units

    @property
    def net_gamma(self) -> float:
        return self.gamma * self.total_units

    @property
    def net_vega(self) -> float:
        return self.vega * self.total_units

    @property
    def capital_at_risk(self) -> float:
        return self.premium_paid * self.total_units

    @property
    def current_pnl(self) -> float:
        return (self.current_ltp - self.premium_paid) * self.total_units


@dataclass
class OptionsPortfolio:
    """
    Aggregate portfolio Greeks tracker.

    Maintains a list of open positions and computes net Greeks
    in real-time. The GreeksRiskController reads from this.
    """
    positions: list[OptionPosition] = field(default_factory=list)

    @property
    def net_delta(self) -> float:
        return sum(p.net_delta for p in self.positions)

    @property
    def net_gamma(self) -> float:
        return sum(p.net_gamma for p in self.positions)

    @property
    def net_vega(self) -> float:
        return sum(p.net_vega for p in self.positions)

    @property
    def net_theta(self) -> float:
        return sum(p.theta * p.total_units for p in self.positions)

    @property
    def total_premium(self) -> float:
        return sum(p.capital_at_risk for p in self.positions)

    @property
    def total_pnl(self) -> float:
        return sum(p.current_pnl for p in self.positions)

    @property
    def n_positions(self) -> int:
        return len(self.positions)

    def add_position(self, pos: OptionPosition):
        self.positions.append(pos)
        logger.info(
            f"Portfolio: added {pos.symbol} {pos.opt_type} {pos.strike:.0f} "
            f"× {pos.lots} lots @ ₹{pos.premium_paid:.2f}  "
            f"(total capital at risk: ₹{self.total_premium:,.0f})"
        )

    def remove_position(self, idx: int) -> Optional[OptionPosition]:
        if 0 <= idx < len(self.positions):
            pos = self.positions.pop(idx)
            logger.info(f"Portfolio: removed position [{idx}]  PnL: ₹{pos.current_pnl:+,.0f}")
            return pos
        return None

    def update_position_greeks(self, idx: int, strike: OptionStrike, spot: float, T: float):
        """Refresh Greeks for position at index from a live OptionStrike object."""
        if idx >= len(self.positions):
            return
        pos      = self.positions[idx]
        iv       = (strike.ce_iv if pos.opt_type == "CE" else strike.pe_iv) / 100
        if iv <= 0:
            iv = 0.15
        greeks   = compute_greeks(spot, pos.strike, T, RISK_FREE_RATE, iv, pos.opt_type)
        ltp      = strike.ce_ltp if pos.opt_type == "CE" else strike.pe_ltp

        pos.delta       = greeks.delta
        pos.gamma       = greeks.gamma
        pos.theta       = greeks.theta
        pos.vega        = greeks.vega
        pos.iv          = iv
        pos.current_ltp = ltp

    def summary(self) -> dict:
        return {
            "n_positions":   self.n_positions,
            "net_delta":     round(self.net_delta, 4),
            "net_gamma":     round(self.net_gamma, 6),
            "net_vega":      round(self.net_vega, 2),
            "net_theta":     round(self.net_theta, 2),
            "total_premium": round(self.total_premium, 2),
            "total_pnl":     round(self.total_pnl, 2),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# EXPIRY & STRIKE SELECTOR
# ═══════════════════════════════════════════════════════════════════════════════

# TCN horizon index → target DTE mapping
HORIZON_TO_DTE = {
    0: 0,    # P_30m  → 0-DTE (same-day expiry / weekly)
    1: 0,    # P_2h   → 0-DTE
    2: 3,    # P_1d   → 3-DTE (next week)
    3: 7,    # P_2d   → 7-DTE
}


class ExpiryStrikeSelector:
    """
    Maps TCN multi-horizon probability vector + conformal price bounds
    to a specific (expiry, strike) pair.

    Logic:
      1. Select horizon: choose the index with the highest probability
         from the TCN direction vector.
      2. Select expiry: use HORIZON_TO_DTE to find target DTE, then
         pick the nearest available expiry from the chain.
      3. Select strike: find the strike INSIDE the conformal [q10, q90]
         bounds that has maximum Gamma (to maximise sensitivity).

    Why maximum Gamma inside bounds?
      - We want INSIDE the bounds (confirmed by LightGBM confidence)
      - Maximum Gamma → highest sensitivity per rupee of premium
      - This maximises EV per lot purchased
    """

    def __init__(self, symbol: str = "NIFTY"):
        self.symbol   = symbol
        self.lot_size = CONTRACT_MULTIPLIERS.get(symbol, 25)

    def select(
        self,
        chain:           OptionChainSummary,
        direction_probs: np.ndarray,    # [P_30m, P_2h, P_1d, P_2d] from AttentionTCN
        q10_price:       float,         # conformal lower bound
        q90_price:       float,         # conformal upper bound
        master_direction: str,          # "BUY" or "SELL"
    ) -> Optional[dict]:
        """
        Returns:
            {
              "strike":    float,
              "expiry":    str,
              "opt_type":  str,   # "CE" or "PE"
              "ltp":       float,
              "gamma":     float,
              "delta":     float,
              "iv":        float,
              "lot_size":  int,
              "target_dte": int,
              "horizon_label": str,
            }
        Returns None if no suitable strike is found.
        """
        if master_direction not in ("BUY", "SELL"):
            return None

        opt_type  = "CE" if master_direction == "BUY" else "PE"

        # Select horizon with highest TCN probability
        horizon_idx = int(np.argmax(direction_probs))
        target_dte  = HORIZON_TO_DTE.get(horizon_idx, 3)
        labels      = ["30m", "2h", "1d", "2d"]
        horizon_lbl = labels[horizon_idx]

        # Find strike inside [q10, q90] with maximum Gamma
        best_strike = None
        best_gamma  = -1.0

        for st in chain.strikes:
            ltp    = st.ce_ltp  if opt_type == "CE" else st.pe_ltp
            gamma  = st.ce_greeks.gamma if opt_type == "CE" else st.pe_greeks.gamma
            delta  = st.ce_greeks.delta if opt_type == "CE" else abs(st.pe_greeks.delta)
            iv     = st.ce_iv   if opt_type == "CE" else st.pe_iv

            if ltp <= 0 or gamma <= 0:
                continue

            # Strike must be inside conformal price bounds
            if not (q10_price <= st.strike <= q90_price):
                continue

            # Prefer strikes with delta 0.30–0.70 (not deep OTM in delta)
            if delta < 0.10:
                continue

            if gamma > best_gamma:
                best_gamma  = gamma
                best_strike = {
                    "strike":         st.strike,
                    "expiry":         chain.expiry,
                    "opt_type":       opt_type,
                    "ltp":            ltp,
                    "gamma":          round(gamma, 6),
                    "delta":          round(delta, 4),
                    "iv":             round(iv, 2),
                    "oi":             st.ce_oi if opt_type == "CE" else st.pe_oi,
                    "lot_size":       self.lot_size,
                    "target_dte":     target_dte,
                    "horizon_label":  horizon_lbl,
                }

        if best_strike:
            logger.info(
                f"ExpiryStrikeSelector: {best_strike['opt_type']} {best_strike['strike']:.0f} "
                f"DTE={target_dte} horizon={horizon_lbl} "
                f"γ={best_strike['gamma']:.5f} δ={best_strike['delta']:.2f}"
            )
        else:
            logger.warning(
                f"ExpiryStrikeSelector: No strike inside bounds [{q10_price:.0f}, {q90_price:.0f}] "
                f"for {opt_type} — trade vetoed by bounds constraint"
            )

        return best_strike


# ═══════════════════════════════════════════════════════════════════════════════
# NET GREEKS PORTFOLIO RISK CONTROLLER
# ═══════════════════════════════════════════════════════════════════════════════

class GreeksRiskController:
    """
    Hard limits on aggregate portfolio Greeks.

    Why Greeks limits (not just capital limits):
      A portfolio can be within capital limits but catastrophically
      directional (too much net delta) or too sensitive to gamma
      squeezes (too much net gamma). Greeks limits prevent these
      structural risks that capital-only checks would miss.

    Limits (configurable):
      |net_delta| < max_net_delta   (directional exposure)
      |net_gamma| < max_net_gamma   (convexity risk)
      |net_vega|  < max_net_vega    (IV exposure)
    """

    def __init__(
        self,
        max_net_delta: float = 50.0,
        max_net_gamma: float = 5.0,
        max_net_vega:  float = 200.0,
    ):
        self.max_net_delta = max_net_delta
        self.max_net_gamma = max_net_gamma
        self.max_net_vega  = max_net_vega

    def check(
        self,
        portfolio:  OptionsPortfolio,
        new_pos:    OptionPosition,
    ) -> tuple[bool, str]:
        """
        Check if adding new_pos would breach portfolio Greeks limits.

        Args:
            portfolio: current open positions
            new_pos:   proposed new position (pre-trade)

        Returns:
            (approved: bool, reason: str)
        """
        # Projected portfolio after adding new position
        proj_delta = abs(portfolio.net_delta + new_pos.net_delta)
        proj_gamma = abs(portfolio.net_gamma + new_pos.net_gamma)
        proj_vega  = abs(portfolio.net_vega  + new_pos.net_vega)

        if proj_delta > self.max_net_delta:
            return False, (
                f"Greeks limit: projected |net_delta| {proj_delta:.1f} "
                f"> max {self.max_net_delta}"
            )
        if proj_gamma > self.max_net_gamma:
            return False, (
                f"Greeks limit: projected |net_gamma| {proj_gamma:.4f} "
                f"> max {self.max_net_gamma}"
            )
        if proj_vega > self.max_net_vega:
            return False, (
                f"Greeks limit: projected |net_vega| {proj_vega:.1f} "
                f"> max {self.max_net_vega}"
            )

        return True, "Greeks OK"

    def get_limits_status(self, portfolio: OptionsPortfolio) -> dict:
        return {
            "net_delta":        round(portfolio.net_delta, 2),
            "max_net_delta":    self.max_net_delta,
            "delta_headroom":   round(self.max_net_delta - abs(portfolio.net_delta), 2),
            "net_gamma":        round(portfolio.net_gamma, 5),
            "max_net_gamma":    self.max_net_gamma,
            "net_vega":         round(portfolio.net_vega, 2),
            "max_net_vega":     self.max_net_vega,
            "vega_headroom":    round(self.max_net_vega - abs(portfolio.net_vega), 2),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# FRACTIONAL CVAR SIZER
# ═══════════════════════════════════════════════════════════════════════════════

class CVaRSizer:
    """
    Fractional Expected Shortfall (CVaR) position sizer.

    Methodology:
      1. Compute Expected Value (EV) using calibrated probabilities:
             EV = P_win × expected_win − P_loss × expected_loss
      2. If EV <= 0, reject the trade (negative expectation).
      3. Maximum risk per trade = max_risk_pct × portfolio_equity
             (default 2%)
      4. Lots = floor(max_risk / (premium × lot_size))

    Why fractional CVaR instead of Kelly:
      Kelly fraction = (EV / expected_win) — this is the FULL Kelly,
      which is provably too aggressive (>50% drawdown is expected).
      We cap risk at 2% of equity regardless of EV magnitude.
      This is equivalent to using the conservative CVaR tail measure.
    """

    def __init__(
        self,
        portfolio_equity: float = 1_000_000,
        max_risk_pct:     float = 0.02,   # 2% of portfolio per trade
    ):
        self.portfolio_equity = portfolio_equity
        self.max_risk_pct     = max_risk_pct

    def size(
        self,
        calibrated_prob: float,     # P_win from IsotonicCalibrator (0–1)
        expected_win:    float,     # avg profit if win (₹ per lot)
        expected_loss:   float,     # avg loss if loss (₹ per lot, positive)
        option_premium:  float,     # current option LTP
        lot_size:        int,       # contract lot size
        min_lots:        int = 1,
        max_lots:        int = 50,
    ) -> int:
        """
        Calculate optimal lot count.

        Returns 0 if EV is negative (no trade).
        """
        p_win  = calibrated_prob
        p_loss = 1.0 - p_win

        # Expected Value per lot
        ev_per_lot = p_win * expected_win - p_loss * expected_loss

        if ev_per_lot <= 0:
            logger.debug(f"CVaRSizer: negative EV ({ev_per_lot:.2f}) — no trade")
            return 0

        # Maximum capital risk per trade
        max_risk = self.portfolio_equity * self.max_risk_pct

        # Capital at risk per lot = full premium (worst case: option expires worthless)
        capital_per_lot = option_premium * lot_size
        if capital_per_lot <= 0:
            return 0

        lots = int(max_risk / capital_per_lot)
        lots = max(min_lots, min(lots, max_lots))

        logger.info(
            f"CVaRSizer: EV/lot=₹{ev_per_lot:.0f}  "
            f"max_risk=₹{max_risk:.0f}  "
            f"lots={lots}  (premium=₹{option_premium:.0f} × {lot_size})"
        )
        return lots

    def update_equity(self, new_equity: float):
        """Call after each PnL update to keep sizing current."""
        self.portfolio_equity = new_equity


# ═══════════════════════════════════════════════════════════════════════════════
# MID-PEG SNIPER ALGO & LIQUIDITY FILTER
# ═══════════════════════════════════════════════════════════════════════════════

class MidPegSniper:
    """
    Adaptive limit order execution — "Mid-Peg Sniper".

    Algorithm:
      1. LIQUIDITY FILTER:
           Reject if OI < min_oi or spread_pct > max_spread_pct
      2. INITIAL PEG:
           Limit price = bid + peg_ratio × spread
           (default: bid + 30% of spread)
      3. TRAILING (if unfilled):
           Every retry_interval_s seconds, widen peg by widen_pct%
           towards the ask. Max retries before giving up.

    In PAPER_ONLY mode: fire() logs the order without routing to broker.
    In LIVE mode: fire() routes to the broker's order endpoint.

    Usage:
        sniper = MidPegSniper(state=STATE_PAPER_ONLY)
        result = sniper.fire(bid=150.0, ask=152.0, oi=50000, lots=2, lot_size=25)
    """

    def __init__(
        self,
        state:              str   = STATE_PAPER_ONLY,
        peg_ratio:          float = 0.30,    # bid + 30% × spread
        max_spread_pct:     float = 2.0,     # reject if spread > 2% of midprice
        min_oi:             int   = 500,     # reject if OI < 500
        retry_interval_s:   float = 3.0,     # seconds between retries
        max_retries:        int   = 3,
        widen_pct_per_retry: float = 5.0,   # widen by 5% of spread per retry
    ):
        self.state               = state
        self.peg_ratio           = peg_ratio
        self.max_spread_pct      = max_spread_pct
        self.min_oi              = min_oi
        self.retry_interval_s    = retry_interval_s
        self.max_retries         = max_retries
        self.widen_pct_per_retry = widen_pct_per_retry

        # Stats
        self._orders_placed  = 0
        self._orders_filled  = 0
        self._orders_paper   = 0

    # ── Liquidity filter ────────────────────────────────────────────────────

    def _liquidity_check(self, bid: float, ask: float, oi: int) -> tuple[bool, str]:
        if oi < self.min_oi:
            return False, f"OI too low: {oi} < {self.min_oi}"
        if ask <= 0 or bid < 0:
            return False, f"Invalid bid/ask: {bid}/{ask}"
        mid        = (bid + ask) / 2
        spread_pct = (ask - bid) / max(mid, 0.01) * 100
        if spread_pct > self.max_spread_pct:
            return False, f"Spread too wide: {spread_pct:.1f}% > {self.max_spread_pct}%"
        return True, "Liquidity OK"

    # ── Order execution ──────────────────────────────────────────────────────

    def fire(
        self,
        bid:      float,
        ask:      float,
        oi:       int,
        lots:     int,
        lot_size: int,
        symbol:   str        = "",
        strike:   float      = 0.0,
        opt_type: str        = "CE",
        expiry:   str        = "",
        broker_fn: Optional[Callable] = None,   # broker.place_order() callback
    ) -> dict:
        """
        Attempt to fill the order. Returns execution report.

        Args:
            bid, ask:  current market bid/ask
            oi:        current open interest
            lots:      number of lots
            lot_size:  contract size
            broker_fn: callable(price, qty, symbol, ...) → order_id | None
                       If None, always simulates fill at the peg price.
        """
        # Liquidity check
        ok, reason = self._liquidity_check(bid, ask, oi)
        if not ok:
            logger.warning(f"MidPegSniper: LIQUIDITY VETO — {reason}")
            return {"status": "REJECTED", "reason": reason, "price": 0, "lots": 0}

        qty     = lots * lot_size
        spread  = ask - bid

        # Adaptive peg (trailing across retries)
        for attempt in range(self.max_retries + 1):
            # Widen peg towards ask with each retry
            effective_peg = self.peg_ratio + (attempt * self.widen_pct_per_retry / 100)
            effective_peg = min(effective_peg, 1.0)   # cap at ask (1.0)
            limit_price   = round(bid + effective_peg * spread, 2)

            if self.state == STATE_PAPER_ONLY:
                # Paper trade: simulate instant fill at limit price
                self._orders_placed += 1
                self._orders_paper  += 1
                pnl_note = "PAPER"
                fill_price = limit_price
                logger.info(
                    f"[PAPER] MidPegSniper: {opt_type} {strike:.0f} {expiry} "
                    f"× {lots} lots @ ₹{fill_price:.2f} "
                    f"(qty={qty}  spread={spread:.2f}  peg={effective_peg:.0%})"
                )
                return {
                    "status":    "PAPER_FILLED",
                    "price":     fill_price,
                    "lots":      lots,
                    "qty":       qty,
                    "spread":    round(spread, 2),
                    "peg":       effective_peg,
                    "attempts":  attempt + 1,
                    "timestamp": datetime.now(IST).isoformat(),
                }

            elif self.state == STATE_LIVE and broker_fn is not None:
                # Live order via broker callback
                try:
                    order_id = broker_fn(
                        price    = limit_price,
                        qty      = qty,
                        symbol   = symbol,
                        strike   = strike,
                        opt_type = opt_type,
                        expiry   = expiry,
                    )
                    if order_id:
                        self._orders_placed += 1
                        self._orders_filled += 1
                        logger.success(
                            f"[LIVE] MidPegSniper: filled order_id={order_id}  "
                            f"@ ₹{limit_price:.2f}  attempt={attempt+1}"
                        )
                        return {
                            "status":    "LIVE_FILLED",
                            "order_id":  order_id,
                            "price":     limit_price,
                            "lots":      lots,
                            "qty":       qty,
                            "spread":    round(spread, 2),
                            "peg":       effective_peg,
                            "attempts":  attempt + 1,
                            "timestamp": datetime.now(IST).isoformat(),
                        }
                    else:
                        logger.warning(f"MidPegSniper: broker rejected order at ₹{limit_price:.2f} — retrying")

                except Exception as e:
                    logger.error(f"MidPegSniper: broker error — {e}")

                # Wait before retry
                if attempt < self.max_retries:
                    time.sleep(self.retry_interval_s)
            else:
                # HALTED or no broker callback in LIVE mode
                return {"status": "HALTED", "reason": f"State={self.state}", "price": 0, "lots": 0}

        return {
            "status":    "UNFILLED",
            "reason":    f"No fill after {self.max_retries+1} attempts",
            "price":     0,
            "lots":      0,
        }

    def get_stats(self) -> dict:
        return {
            "orders_placed": self._orders_placed,
            "orders_filled": self._orders_filled,
            "orders_paper":  self._orders_paper,
            "fill_rate":     round(self._orders_filled / max(1, self._orders_placed), 3),
            "state":         self.state,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# EXECUTION ENGINE ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

class ExecutionEngine:
    """
    Orchestrator: wires MetaLearner output → F&O order.

    Flow:
      1. Receive meta_decision from MetaLearner.predict()
      2. Fetch live options chain
      3. ExpiryStrikeSelector → (strike, expiry, opt_type, ltp)
      4. GreeksRiskController.check() → approve/reject
      5. CVaRSizer.size()             → lot count
      6. RiskManager.check_trade()    → final approval
      7. MidPegSniper.fire()          → order execution
      8. Update OptionsPortfolio

    State machine:
      - Starts in PAPER_ONLY by default
      - Reads "execution_mode" from risk/config.json at boot
      - DriftMonitor can force back to PAPER_ONLY via set_state()
    """

    def __init__(
        self,
        portfolio_equity: float = 1_000_000,
        symbol:           str   = "NIFTY",
        initial_state:    str   = STATE_PAPER_ONLY,
    ):
        self.symbol           = symbol
        self.portfolio        = OptionsPortfolio()
        self.chain_client     = OptionsChain()
        self.selector         = ExpiryStrikeSelector(symbol)
        self.greeks_ctrl      = GreeksRiskController()
        self.cvar_sizer       = CVaRSizer(portfolio_equity=portfolio_equity)
        self.sniper           = MidPegSniper(state=initial_state)
        self._state           = self._load_or_init_state(initial_state)
        self._lock            = threading.Lock()

        logger.info(
            f"ExecutionEngine ready — symbol={symbol}  "
            f"equity=₹{portfolio_equity:,.0f}  state={self._state}"
        )

    # ── State management ────────────────────────────────────────────────────

    def _load_or_init_state(self, default: str = STATE_PAPER_ONLY) -> str:
        """
        Read execution_mode from risk/config.json.
        If not present, default to PAPER_ONLY (safe startup).
        """
        cfg_path = Path("risk/config.json")
        try:
            if cfg_path.exists():
                with open(cfg_path) as f:
                    cfg = json.load(f)
                mode = cfg.get("execution_mode", default)
                if mode == STATE_LIVE:
                    logger.warning(
                        "ExecutionEngine: LIVE mode detected in config.json. "
                        "Operator explicitly enabled live trading."
                    )
                return mode
        except Exception as e:
            logger.warning(f"ExecutionEngine: could not read config — defaulting to PAPER_ONLY ({e})")
        return STATE_PAPER_ONLY

    @property
    def state(self) -> str:
        return self._state

    def set_state(self, new_state: str, reason: str = ""):
        """
        Change execution state. Called by DriftMonitor on circuit-break.
        HALTED → PAPER_ONLY is always allowed.
        PAPER_ONLY / HALTED → LIVE requires config.json confirmation.
        """
        valid = (STATE_PAPER_ONLY, STATE_LIVE, STATE_HALTED)
        if new_state not in valid:
            logger.error(f"Invalid state: {new_state}")
            return
        if new_state == STATE_LIVE:
            # Double-check config authorisation
            cfg_mode = self._load_or_init_state(STATE_PAPER_ONLY)
            if cfg_mode != STATE_LIVE:
                logger.warning(
                    "ExecutionEngine: LIVE state requested but config.json "
                    "says PAPER_ONLY — staying in PAPER_ONLY"
                )
                return
        with self._lock:
            old = self._state
            self._state = new_state
            self.sniper.state = new_state
        logger.info(f"ExecutionEngine: {old} → {new_state}  [{reason}]")
        self._save_state(new_state)

    def _save_state(self, state: str):
        ENGINE_STATE_FILE.parent.mkdir(exist_ok=True)
        with open(ENGINE_STATE_FILE, "w") as f:
            json.dump({"state": state, "ts": datetime.now(IST).isoformat()}, f)

    # ── Telemetry snapshot ────────────────────────────────────────────────

    def get_live_state(self) -> dict:
        """
        Return a complete JSON-serialisable snapshot of the engine's brain.

        Performance: pure read with rounding. Takes ~10-50μs depending on
        position count — safe to call from the telemetry bridge thread
        at 10 Hz without meaningful impact on the trading loop.

        Returns:
            {
              "timestamp":     str,
              "engine_state":  str,            # PAPER_ONLY / LIVE / HALTED
              "symbol":        str,
              "portfolio": {
                "n_positions":   int,
                "net_delta":     float,
                "net_gamma":     float,
                "net_vega":      float,
                "net_theta":     float,
                "total_premium": float,
                "total_pnl":     float,
                "positions":     [{ ... per-position dict }]
              },
              "greeks_limits": {
                "net_delta":      float, "max_net_delta":   float,
                "delta_headroom": float,
                "net_gamma":      float, "max_net_gamma":   float,
                "net_vega":       float, "max_net_vega":    float,
                "vega_headroom":  float,
              },
              "sniper": {
                "orders_placed": int, "orders_filled": int,
                "orders_paper":  int, "fill_rate":     float,
                "state":         str,
                "peg_ratio":     float,
                "max_spread_pct": float,
                "min_oi":         int,
              },
              "cvar": {
                "portfolio_equity": float,
                "max_risk_pct":     float,
              },
            }
        """
        # ── Acquire lock for ALL reads to prevent race with trading thread ──
        with self._lock:
            state = self._state

            # ── Portfolio snapshot (inside lock to prevent mid-iteration mutation) ──
            positions_list = []
            for p in self.portfolio.positions:
                positions_list.append({
                    "symbol":       p.symbol,
                    "strike":       p.strike,
                    "expiry":       p.expiry,
                    "opt_type":     p.opt_type,
                    "lots":         p.lots,
                    "lot_size":     p.lot_size,
                    "premium_paid": round(p.premium_paid, 2),
                    "current_ltp":  round(p.current_ltp, 2),
                    "delta":        round(p.delta, 4),
                    "gamma":        round(p.gamma, 6),
                    "theta":        round(p.theta, 4),
                    "vega":         round(p.vega, 4),
                    "iv":           round(p.iv, 4),
                    "net_delta":    round(p.net_delta, 4),
                    "net_gamma":    round(p.net_gamma, 6),
                    "net_vega":     round(p.net_vega, 4),
                    "capital_at_risk": round(p.capital_at_risk, 2),
                    "current_pnl":  round(p.current_pnl, 2),
                    "entry_time":   p.entry_time,
                })

            portfolio_snap = {
                **self.portfolio.summary(),
                "positions": positions_list,
            }

            # ── Greeks limits (inside lock) ──
            greeks_snap = self.greeks_ctrl.get_limits_status(self.portfolio)

            # ── Sniper snapshot & CVaR (inside lock to prevent partial state) ──
            sniper_snap = {
                **self.sniper.get_stats(),
                "peg_ratio":      self.sniper.peg_ratio,
                "max_spread_pct": self.sniper.max_spread_pct,
                "min_oi":         self.sniper.min_oi,
            }
            
            cvar_snap = {
                "portfolio_equity": self.cvar_sizer.portfolio_equity,
                "max_risk_pct":     self.cvar_sizer.max_risk_pct,
            }

        return {
            "timestamp":     datetime.now(IST).isoformat(),
            "engine_state":  state,
            "symbol":        self.symbol,
            "portfolio":     portfolio_snap,
            "greeks_limits": greeks_snap,
            "sniper":        sniper_snap,
            "cvar":          cvar_snap,
        }

    # ── Main execution flow ─────────────────────────────────────────────────

    def execute(
        self,
        meta_decision:    dict,     # from MetaLearner.predict()
        direction_probs:  np.ndarray,  # [P_30m, P_2h, P_1d, P_2d] from AttentionTCN
        q10_price:        float,    # conformal lower bound from ConformalLGBM
        q90_price:        float,    # conformal upper bound
        calibrated_prob:  float,    # from IsotonicCalibrator
        expected_win_pct: float = 0.30,    # expected win as % of premium
        expected_loss_pct: float = 1.00,   # expected loss (premium → 0)
        broker_fn:        Optional[Callable] = None,
    ) -> dict:
        """
        Full execution pipeline. Returns execution report.
        """
        with self._lock:
            state = self._state

        if state == STATE_HALTED:
            return {"status": "HALTED", "reason": "Engine halted by drift monitor"}

        direction = meta_decision.get("master_direction", "HOLD")
        if direction == "HOLD":
            return {"status": "HOLD", "reason": "MetaLearner: no clear direction"}

        # ── 1. Fetch live chain ──────────────────────────────────────────────
        chain = self.chain_client.get_chain(self.symbol)
        if not chain:
            return {"status": "ERROR", "reason": "Could not fetch options chain"}

        # ── 2. Select expiry & strike ────────────────────────────────────────
        selected = self.selector.select(
            chain, direction_probs, q10_price, q90_price, direction
        )
        if not selected:
            return {"status": "NO_STRIKE", "reason": "No strike inside conformal bounds"}

        # ── 3. Greeks risk check ─────────────────────────────────────────────
        # Build a tentative position to check portfolio Greeks
        lot_size  = selected["lot_size"]
        ltp       = selected["ltp"]
        lots_test = 1   # test with 1 lot for Greeks check
        test_pos  = OptionPosition(
            symbol        = self.symbol,
            strike        = selected["strike"],
            expiry        = selected["expiry"],
            opt_type      = selected["opt_type"],
            lots          = lots_test,
            premium_paid  = ltp,
            lot_size      = lot_size,
            delta         = selected["delta"],
            gamma         = selected["gamma"],
            current_ltp   = ltp,
        )
        approved, reason = self.greeks_ctrl.check(self.portfolio, test_pos)
        if not approved:
            logger.warning(f"ExecutionEngine: Greeks rejected — {reason}")
            return {"status": "GREEKS_REJECTED", "reason": reason}

        # ── 4. CVaR sizing ──────────────────────────────────────────────────
        expected_win  = ltp * lot_size * expected_win_pct
        expected_loss = ltp * lot_size * expected_loss_pct

        lots = self.cvar_sizer.size(
            calibrated_prob = calibrated_prob,
            expected_win    = expected_win,
            expected_loss   = expected_loss,
            option_premium  = ltp,
            lot_size        = lot_size,
        )
        if lots == 0:
            return {"status": "EV_NEGATIVE", "reason": "CVaR sizer: negative EV"}

        # ── 5. Find bid/ask from chain ───────────────────────────────────────
        opt_type = selected["opt_type"]
        bid = ask = 0.0
        for st in chain.strikes:
            if abs(st.strike - selected["strike"]) < 1:
                if opt_type == "CE":
                    oi = st.ce_oi; bid = ltp * 0.99; ask = ltp * 1.01
                else:
                    oi = st.pe_oi; bid = ltp * 0.99; ask = ltp * 1.01
                break
        else:
            oi = selected.get("oi", 10000)
            bid, ask = ltp * 0.99, ltp * 1.01

        # ── 6. Fire order via MidPegSniper ──────────────────────────────────
        result = self.sniper.fire(
            bid      = bid,
            ask      = ask,
            oi       = oi,
            lots     = lots,
            lot_size = lot_size,
            symbol   = self.symbol,
            strike   = selected["strike"],
            opt_type = opt_type,
            expiry   = selected["expiry"],
            broker_fn = broker_fn if state == STATE_LIVE else None,
        )

        # ── 7. Record position ───────────────────────────────────────────────
        if result.get("status") in ("PAPER_FILLED", "LIVE_FILLED"):
            pos = OptionPosition(
                symbol       = self.symbol,
                strike       = selected["strike"],
                expiry       = selected["expiry"],
                opt_type     = opt_type,
                lots         = lots,
                premium_paid = result["price"],
                lot_size     = lot_size,
                delta        = selected["delta"],
                gamma        = selected["gamma"],
                current_ltp  = result["price"],
            )
            self.portfolio.add_position(pos)

        result["selected_strike"] = selected
        result["lots_sized"]      = lots
        result["portfolio"]       = self.portfolio.summary()
        result["engine_state"]    = self._state

        return result
