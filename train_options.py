"""
train_options.py — AlphaYantra v9: Options Model Training Pipeline
═══════════════════════════════════════════════════════════════════════
Trains all 4 missing v9 neural models from historical NSE F&O Bhavcopy
data stored in data/bhavcopy.db.

Prerequisite:
    python -m data.bhavcopy --backfill    (need ≥200 trading days)

Usage:
    python train_options.py               (full pipeline)
    python train_options.py --skip-tcn    (skip AttentionTCN if GPU-poor)
    python train_options.py --status      (check bhavcopy DB readiness)

Output files:
    models/saved/vol_cnn.pt               VolatilityCNN
    models/saved/default/attn_tcn.pt      AttentionTCN
    models/saved/default/catboost_barrier.cbm
    models/saved/default/qlgbm_lo.pkl     ConformalLGBM lower
    models/saved/default/qlgbm_hi.pkl     ConformalLGBM upper
    models/saved/default/conformal_meta.pkl
    models/saved/default/iso_cal_catboost.pkl
    models/saved/default/hmm_regime.pkl
"""

from __future__ import annotations

import sys
import sqlite3
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from datetime import date, datetime
from scipy.stats import norm
from loguru import logger

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

DB_PATH       = Path("data/bhavcopy.db")
MODEL_DIR     = Path("models/saved")
DEFAULT_DIR   = MODEL_DIR / "default"
DEFAULT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE 1: BLACK-SCHOLES IMPLIED VOLATILITY SOLVER
# ═══════════════════════════════════════════════════════════════════════════

def _bs_price(S: float, K: float, T: float, r: float,
              sigma: float, option_type: str,
              q: float = 0.0) -> float:
    """
    Black-Scholes European option price WITH continuous dividend yield.

    S     = Spot price
    K     = Strike price
    T     = Time to expiry in years (must be > 0)
    r     = Risk-free rate (annualised, e.g. 0.065 for 6.5%)
    sigma = Implied volatility (annualised)
    option_type = 'CE' or 'PE'
    q     = Continuous dividend yield (0.012 for NIFTY ~1.2%)

    Math (Merton's extension for dividend yield):
        S_adj = S · e^(-qT)
        d1 = (ln(S_adj/K) + (r + σ²/2)·T) / (σ·√T)
        d2 = d1 − σ·√T
        Call = S_adj·N(d1) − K·e^(−rT)·N(d2)
        Put  = K·e^(−rT)·N(−d2) − S_adj·N(−d1)
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    S_adj  = S * np.exp(-q * T)      # dividend-adjusted spot
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S_adj / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    if option_type == "CE":
        return float(S_adj * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    else:  # PE
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S_adj * norm.cdf(-d1))


def _bs_vega(S: float, K: float, T: float, r: float, sigma: float,
             q: float = 0.0) -> float:
    """
    Black-Scholes Vega = ∂C/∂σ = S_adj·√T·n(d1).

    n(d1) is the standard normal PDF.
    Vega is the same for calls and puts.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    S_adj  = S * np.exp(-q * T)
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S_adj / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    return float(S_adj * sqrt_T * norm.pdf(d1))


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float = 0.065,
    option_type: str = "CE",
    q: float = 0.012,
    max_iter: int = 50,
    tol: float = 0.01,
) -> float:
    """
    Newton-Raphson implied volatility solver with dividend yield.

    Finds σ such that BS(σ, q) = market_price.

    Update rule:  σ_new = σ − (BS(σ) − market) / Vega(σ)

    Safety nets:
      - Vega floor at 1e-6 to prevent divide-by-zero explosion
        on deep OTM/ITM options (d1 → ±∞ makes Vega → 0).
      - Returns NaN if non-convergent.
      - Clamps output to [0.03, 3.0].
    """
    if market_price <= 0 or T <= 0 or S <= 0 or K <= 0:
        return np.nan

    # Initial guess: Brenner-Subrahmanyam approximation
    # σ₀ ≈ C_market · √(2π) / (S · √T)
    sigma = market_price * np.sqrt(2.0 * np.pi) / (S * np.sqrt(T))
    sigma = np.clip(sigma, 0.05, 2.0)

    last_valid_sigma = sigma  # track last safe value

    for _ in range(max_iter):
        price = _bs_price(S, K, T, r, sigma, option_type, q)
        vega  = _bs_vega(S, K, T, r, sigma, q)

        # ── SAFETY NET 1: Vega divide-by-zero trap ──────────────
        # Deep OTM/ITM options have Vega → 0. Dividing by a tiny
        # Vega sends sigma to ±99999, crashing the solver.
        if vega < 1e-6:
            break  # fall back to last_valid_sigma

        diff = price - market_price
        if abs(diff) < tol:
            return float(np.clip(sigma, 0.03, 3.0))

        last_valid_sigma = sigma
        sigma -= diff / vega
        sigma  = max(sigma, 0.01)  # prevent negative vol

    # If reached here, check if close enough despite max_iter
    final_price = _bs_price(S, K, T, r, last_valid_sigma, option_type, q)
    if abs(final_price - market_price) < tol * 5:
        return float(np.clip(last_valid_sigma, 0.03, 3.0))

    return np.nan


def solve_iv_vectorised(
    df: pd.DataFrame, spot: float, risk_free: float = 0.065
) -> pd.DataFrame:
    """
    Solve IV for every row in a DataFrame of options contracts.

    Expects columns: strike, option_type, settle_price, dte_years
    Adds column: iv
    """
    ivs = []
    for _, row in df.iterrows():
        iv = implied_volatility(
            market_price = row["settle_price"],
            S            = spot,
            K            = row["strike"],
            T            = row["dte_years"],
            r            = risk_free,
            option_type  = row["option_type"],
        )
        ivs.append(iv)
    df = df.copy()
    df["iv"] = ivs
    return df


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE 2: 4×5 IV GRID BUILDER
# ═══════════════════════════════════════════════════════════════════════════

def _select_expiries(expiry_dates: list[date], trade_date: date, n: int = 4) -> list[date]:
    """
    Select the 4 closest expiries to target DTEs: 0, 7, 30, 60 days.

    Returns up to `n` expiries sorted by DTE ascending.
    """
    targets = [0, 7, 30, 60]
    available = sorted(set(expiry_dates))

    selected = []
    for target_dte in targets:
        target_date = trade_date + pd.Timedelta(days=target_dte)
        # Find the closest available expiry to this target
        best = min(available, key=lambda e: abs((e - trade_date).days - target_dte))
        if best not in selected:
            selected.append(best)

    # Sort by DTE ascending and take at most n
    selected.sort(key=lambda e: (e - trade_date).days)
    return selected[:n]


def _select_strikes(all_strikes: np.ndarray, atm_strike: float,
                    step: float = 50.0, n_each_side: int = 2) -> list[float]:
    """
    Select 5 strikes: ATM-2σ, ATM-1σ, ATM, ATM+1σ, ATM+2σ.

    For NIFTY σ step = 50 points (one strike interval).
    Selects the nearest available strike to each target.
    """
    targets = [atm_strike + i * step for i in range(-n_each_side, n_each_side + 1)]
    selected = []
    for t in targets:
        nearest = all_strikes[np.argmin(np.abs(all_strikes - t))]
        selected.append(float(nearest))
    return selected


def build_daily_iv_grids(
    symbol: str = "NIFTY",
    db_path: Path = DB_PATH,
    risk_free: float = 0.065,
    strike_step: float = 50.0,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """
    Build historical 4×5 IV grids from the fo_oi SQLite table.

    Returns:
        meta_df:  DataFrame with columns [trade_date, atm_strike, atm_iv, spot_proxy]
        grids:    list of (4, 5) numpy arrays — one per trading day

    Each grid cell [i, j] = normalised IV at (expiry_i, strike_j).
    Normalised to [0, 1] by dividing by max IV of that day.
    """
    if not db_path.exists():
        raise FileNotFoundError(
            f"Bhavcopy DB not found at {db_path}. "
            "Run: python -m data.bhavcopy --backfill"
        )

    con = sqlite3.connect(str(db_path))

    # Get all unique trading days for this symbol
    days_df = pd.read_sql(
        "SELECT DISTINCT trade_date FROM fo_oi WHERE symbol=? ORDER BY trade_date",
        con, params=(symbol,)
    )
    if days_df.empty:
        con.close()
        raise ValueError(f"No F&O data found for {symbol} in bhavcopy.db")

    trade_dates = days_df["trade_date"].tolist()
    logger.info(f"Building IV grids for {symbol}: {len(trade_dates)} trading days")

    meta_rows = []
    grids     = []
    skipped   = 0

    for day_str in trade_dates:
        try:
            grid, meta = _build_one_day_grid(
                con, day_str, symbol, risk_free, strike_step
            )
            if grid is not None:
                grids.append(grid)
                meta_rows.append(meta)
            else:
                skipped += 1
        except Exception as e:
            logger.debug(f"Grid build error {day_str}: {e}")
            skipped += 1

    con.close()

    if skipped > 0:
        logger.info(f"  Skipped {skipped} days (insufficient data)")
    logger.info(f"  Built {len(grids)} valid IV grids")

    meta_df = pd.DataFrame(meta_rows) if meta_rows else pd.DataFrame()
    return meta_df, grids


def _build_one_day_grid(
    con: sqlite3.Connection,
    day_str: str,
    symbol: str,
    risk_free: float,
    strike_step: float,
) -> tuple[np.ndarray | None, dict | None]:
    """Build a single day's 4×5 IV grid."""

    df = pd.read_sql(
        """SELECT strike, option_type, expiry_date, open_int, settle_price
           FROM fo_oi WHERE trade_date=? AND symbol=?""",
        con, params=(day_str, symbol)
    )

    if len(df) < 10:
        return None, None

    trade_date = date.fromisoformat(day_str)

    # Parse expiry dates
    df["expiry_dt"] = pd.to_datetime(df["expiry_date"], format="%d-%b-%Y",
                                      errors="coerce")
    df = df.dropna(subset=["expiry_dt"])
    if df.empty:
        return None, None

    df["expiry_d"] = df["expiry_dt"].dt.date

    # ATM strike = highest combined OI strike
    strike_oi = df.groupby("strike")["open_int"].sum()
    if strike_oi.empty:
        return None, None
    atm_strike = float(strike_oi.idxmax())
    spot_proxy = atm_strike  # best proxy from EOD data

    # Select 4 expiries and 5 strikes
    all_expiries = sorted(df["expiry_d"].unique())
    sel_expiries = _select_expiries(all_expiries, trade_date, n=4)

    all_strikes  = np.sort(df["strike"].unique())
    sel_strikes  = _select_strikes(all_strikes, atm_strike, strike_step)

    if len(sel_expiries) < 2 or len(sel_strikes) < 5:
        return None, None

    # Build the grid
    grid = np.full((4, 5), np.nan)

    for i, exp in enumerate(sel_expiries):
        if i >= 4:
            break
        dte_days = max(1, (exp - trade_date).days)
        T = dte_days / 365.0

        for j, strike in enumerate(sel_strikes):
            if j >= 5:
                break
            # Prefer CE for ATM and above, PE for below ATM
            opt_type = "CE" if strike >= atm_strike else "PE"

            row = df[
                (df["strike"] == strike) &
                (df["option_type"] == opt_type) &
                (df["expiry_d"] == exp)
            ]

            if row.empty:
                # Try the other option type
                alt_type = "PE" if opt_type == "CE" else "CE"
                row = df[
                    (df["strike"] == strike) &
                    (df["option_type"] == alt_type) &
                    (df["expiry_d"] == exp)
                ]

            if row.empty:
                continue

            settle = float(row.iloc[0]["settle_price"])
            # ── SAFETY NET 2: Liquidity Desert Filter ────────────
            # Far-month OTM options often have stale ₹0.05 premiums
            # that produce nonsense IVs. Skip them.
            if settle <= 0.50:
                continue

            iv = implied_volatility(
                market_price=settle, S=spot_proxy,
                K=strike, T=T, r=risk_free,
                option_type=row.iloc[0]["option_type"],
                q=0.012,  # NIFTY dividend yield ~1.2%
            )
            if np.isfinite(iv):
                grid[i, j] = iv

    # Fill NaN with nearest-neighbor interpolation, then row/column means
    # FIX: Require ≥12/20 valid nodes to prevent over-smoothed surfaces
    valid_mask = np.isfinite(grid)
    n_valid    = int(valid_mask.sum())
    n_nan      = 20 - n_valid
    if n_valid < 12:
        # Too many missing nodes — surface would be meaninglessly smooth
        return None, None

    # Nearest-neighbor fill: for each NaN, use the closest valid node
    # in the same row first (strike axis), then column (expiry axis)
    for i in range(4):
        row = grid[i, :]
        nans = np.where(np.isnan(row))[0]
        vals = np.where(np.isfinite(row))[0]
        if len(vals) > 0 and len(nans) > 0:
            for ni in nans:
                nearest_idx = vals[np.argmin(np.abs(vals - ni))]
                grid[i, ni] = row[nearest_idx]
    # Remaining NaN: column-wise nearest neighbor
    for j in range(5):
        col = grid[:, j]
        nans = np.where(np.isnan(col))[0]
        vals = np.where(np.isfinite(col))[0]
        if len(vals) > 0 and len(nans) > 0:
            for ni in nans:
                nearest_idx = vals[np.argmin(np.abs(vals - ni))]
                grid[ni, j] = col[nearest_idx]
    # Final fallback: global mean (should rarely trigger)
    global_mean = np.nanmean(grid)
    grid[np.isnan(grid)] = global_mean

    # Normalise to [0, 1]
    max_iv = grid.max()
    if max_iv > 0:
        grid = grid / max_iv

    atm_iv = float(grid[0, 2])  # nearest expiry, ATM strike

    meta = {
        "trade_date": day_str,
        "atm_strike": atm_strike,
        "atm_iv":     atm_iv * max_iv,  # un-normalised ATM IV
        "spot_proxy": spot_proxy,
        "max_iv":     float(max_iv),
        "nan_frac":   n_nan / 20.0,  # track imputation fraction
    }

    return grid.astype(np.float32), meta


# ═══════════════════════════════════════════════════════════════════════════
# ENGINE 3: TARGET GENERATOR
# ═══════════════════════════════════════════════════════════════════════════

def build_targets(meta_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build forward-looking targets for all training phases.

    Input: meta_df with columns [trade_date, atm_iv, spot_proxy]

    Output columns added:
        delta_iv_1d   — ATM IV change (next day minus today)
        fwd_ret_1d    — forward 1-day return
        fwd_ret_2d    — forward 2-day return
        dir_1d        — 1 if close[t+1] > close[t] else 0
        dir_2d        — 1 if close[t+2] > close[t] else 0
        barrier_label — triple-barrier label (0/1/2) using ATR proxy
    """
    df = meta_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)

    spot  = df["spot_proxy"].values.astype(float)
    iv    = df["atm_iv"].values.astype(float)
    n     = len(df)

    # ── Delta IV (1-day change) ─────────────────────────────────────
    delta_iv = np.full(n, np.nan)
    delta_iv[:-1] = iv[1:] - iv[:-1]

    # ── Forward returns ─────────────────────────────────────────────
    fwd_ret_1d = np.full(n, np.nan)
    fwd_ret_2d = np.full(n, np.nan)
    fwd_ret_1d[:-1]  = spot[1:] / spot[:-1] - 1.0
    if n > 2:
        fwd_ret_2d[:-2] = spot[2:] / spot[:-2] - 1.0

    # ── Direction labels (binary) ───────────────────────────────────
    dir_1d = np.where(fwd_ret_1d > 0, 1.0, 0.0)
    dir_2d = np.where(fwd_ret_2d > 0, 1.0, 0.0)

    # ── Triple-barrier labels (0=loss, 1=timeout, 2=win) ────────────
    # FIX: Use rolling realised vol (10-day) instead of constant 1.5%
    # so barriers adapt to volatility regime (tight in calm, wide in panic).
    ret_1d_raw = np.zeros(n)
    ret_1d_raw[1:] = spot[1:] / spot[:-1] - 1.0
    rolling_vol = pd.Series(ret_1d_raw).rolling(10, min_periods=3).std().fillna(0.015).values

    barrier_labels = np.ones(n, dtype=int)
    tp_mult = 2.0
    sl_mult = 1.0
    max_hold = 5  # 5 trading days

    for i in range(n - max_hold - 1):
        entry = spot[i]
        # Regime-adaptive ATR: use rolling realised vol * spot
        atr_i = max(rolling_vol[i] * entry, entry * 0.005)  # floor at 0.5%

        upper = entry + tp_mult * atr_i
        lower = entry - sl_mult * atr_i

        for j in range(i + 1, min(i + max_hold + 1, n)):
            # FIX: Scale intraday range by rolling vol (not fixed ±0.5%)
            intra_range = max(rolling_vol[j], 0.003)  # floor 0.3%
            hi_approx = spot[j] * (1.0 + intra_range)
            lo_approx = spot[j] * (1.0 - intra_range)

            if hi_approx >= upper:
                barrier_labels[i] = 2  # upper hit → win
                break
            if lo_approx <= lower:
                barrier_labels[i] = 0  # lower hit → loss
                break
        # else remains 1 (timeout)

    df["delta_iv_1d"]    = delta_iv
    df["fwd_ret_1d"]     = fwd_ret_1d
    df["fwd_ret_2d"]     = fwd_ret_2d
    df["dir_1d"]         = dir_1d
    df["dir_2d"]         = dir_2d
    df["barrier_label"]  = barrier_labels

    return df


def build_feature_matrix(meta_df: pd.DataFrame) -> np.ndarray:
    """
    Build feature matrix for CatBoost / LGBM / HMM from meta_df.

    Returns (n_samples, n_features) numpy array.
    Features: spot, atm_iv, max_iv, iv_changes, returns, vol measures.
    """
    df = meta_df.copy()
    df = df.sort_values("trade_date").reset_index(drop=True)

    spot = df["spot_proxy"].values.astype(float)
    iv   = df["atm_iv"].values.astype(float)

    # Returns
    ret_1d = np.zeros(len(df))
    ret_1d[1:] = spot[1:] / spot[:-1] - 1.0

    ret_5d = pd.Series(spot).pct_change(5).fillna(0).values

    # Realised vol (5-day)
    ret_series = pd.Series(ret_1d)
    rv_5d  = ret_series.rolling(5, min_periods=2).std().fillna(0).values * np.sqrt(252)
    rv_20d = ret_series.rolling(20, min_periods=5).std().fillna(0).values * np.sqrt(252)

    # IV momentum
    iv_change_1d = np.zeros(len(df))
    iv_change_1d[1:] = iv[1:] - iv[:-1]

    iv_change_5d = pd.Series(iv).diff(5).fillna(0).values

    # PCR injection from bhavcopy
    pcr = _get_daily_pcr(meta_df)

    # FIX: Use expanding-window mean for spot normalisation
    # spot/spot[0] creates lookahead bias (dataset-wide constant).
    # Expanding mean only uses data available up to each point.
    expanding_mean = pd.Series(spot).expanding(min_periods=1).mean().values
    spot_norm = spot / np.maximum(expanding_mean, 1.0)

    features = np.column_stack([
        spot_norm,          # [0] normalised spot
        iv,                 # [1] ATM IV
        df["max_iv"].values,# [2] max IV in the grid
        ret_1d,             # [3] 1d return
        ret_5d,             # [4] 5d return
        rv_5d,              # [5] 5d realised vol
        rv_20d,             # [6] 20d realised vol
        iv_change_1d,       # [7] IV 1d change
        iv_change_5d,       # [8] IV 5d change
        pcr,                # [9] PCR
    ]).astype(np.float32)

    # Replace any NaN/Inf with 0
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return features


def _get_daily_pcr(meta_df: pd.DataFrame) -> np.ndarray:
    """Fetch PCR series from bhavcopy DB and align to meta_df dates."""
    try:
        from data.bhavcopy import BhavcopyScraper
        scraper = BhavcopyScraper()
        pcr_series = scraper.get_pcr_series("NIFTY")
        dates = pd.to_datetime(meta_df["trade_date"])
        pcr_vals = []
        for d in dates:
            if d in pcr_series.index:
                pcr_vals.append(float(pcr_series.loc[d]))
            else:
                pcr_vals.append(1.0)  # neutral fallback
        return np.array(pcr_vals, dtype=np.float32)
    except Exception:
        return np.ones(len(meta_df), dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 2: VOLATILITY CNN TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_volatility_cnn(grids: list[np.ndarray], epochs: int = 50) -> None:
    """Train and save the VolatilityCNN."""
    from options.volatility_cnn import VolatilityCNNTrainer, CNN_MODEL_PATH

    logger.info(f"Phase 2: Training VolatilityCNN on {len(grids)} grids...")

    if len(grids) < 50:
        logger.warning(f"Only {len(grids)} grids — accuracy may be poor. "
                       "Need ≥200 for reasonable training.")

    trainer = VolatilityCNNTrainer(lr=1e-3)
    losses  = trainer.fit(grids, epochs=epochs, batch=32)

    trainer.save(CNN_MODEL_PATH)
    logger.success(f"VolatilityCNN saved → {CNN_MODEL_PATH}")
    logger.info(f"  Final loss: {losses[-1]:.4f}  |  First loss: {losses[0]:.4f}")


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 3: ATTENTION-TCN TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_attention_tcn(
    meta_df:   pd.DataFrame,
    grids:     list[np.ndarray],
    epochs:    int = 80,
    seq_len:   int = 30,
    lr:        float = 1e-3,
    batch_size: int = 64,
) -> None:
    """
    Train AttentionTCN on daily features + CNN outputs.

    Multi-task loss:
        L = BCE(direction_probs, dir_targets) + 0.5 · MSE(iv_delta, Δiv_target)
    """
    from models.ml_engine import AttentionTCNModel, TCNBlock  # noqa: F401

    logger.info(f"Phase 3: Training AttentionTCN...")

    df = meta_df.copy().sort_values("trade_date").reset_index(drop=True)

    # ── Build features ──────────────────────────────────────────────
    # Use CNN outputs as features (fear_score, skew_dir)
    from options.volatility_cnn import VolatilityCNNInference, CNN_MODEL_PATH
    cnn = VolatilityCNNInference()
    cnn.load(CNN_MODEL_PATH)

    fear_scores = []
    skew_dirs   = []
    for g in grids:
        result = cnn.predict(g)
        fear_scores.append(result["fear_score"])
        skew_dirs.append(result["skew_dir"])

    # Base features from meta_df
    base_features = build_feature_matrix(meta_df)  # (n_days, 10)
    cnn_features  = np.column_stack([fear_scores, skew_dirs])  # (n_days, 2)

    # Combine: (n_days, 12) total features
    X_all = np.hstack([base_features, cnn_features]).astype(np.float32)
    n_features = X_all.shape[1]

    logger.info(f"  Feature matrix: {X_all.shape}  ({n_features} features)")

    # ── Build targets ───────────────────────────────────────────────
    # Direction targets: [dir_1d, dir_1d, dir_1d, dir_2d]
    # (30min and 2h approximated as same-day with daily data)
    dir_1d = df["dir_1d"].values.astype(np.float32)
    dir_2d = df["dir_2d"].values.astype(np.float32)

    # Shape: (n_days, 4) — [P_30m, P_2h, P_1d, P_2d]
    dir_targets = np.column_stack([dir_1d, dir_1d, dir_1d, dir_2d])

    # ΔIV target
    iv_targets = df["delta_iv_1d"].fillna(0).values.astype(np.float32)

    # ── Create sequences ────────────────────────────────────────────
    n = len(X_all) - seq_len
    if n < 50:
        logger.warning("Too few sequences for TCN training — skipping")
        return

    X_seq    = np.stack([X_all[i : i + seq_len] for i in range(n)])
    y_dir    = dir_targets[seq_len:][:n]
    y_iv     = iv_targets[seq_len:][:n]

    # Replace NaN in targets
    y_dir = np.nan_to_num(y_dir, nan=0.5)
    y_iv  = np.nan_to_num(y_iv,  nan=0.0)

    # ── Time-based train/val split (80/20) ──────────────────────────
    split_idx = int(0.8 * n)
    X_train, X_val = X_seq[:split_idx], X_seq[split_idx:]
    yd_train, yd_val = y_dir[:split_idx], y_dir[split_idx:]
    yi_train, yi_val = y_iv[:split_idx], y_iv[split_idx:]

    logger.info(f"  Train: {len(X_train)}  Val: {len(X_val)} sequences")

    # ── Model ───────────────────────────────────────────────────────
    model = AttentionTCNModel(
        n_features = n_features,
        n_channels = 64,
        n_levels   = 4,
        kernel_size = 3,
        dropout    = 0.2,
        n_heads    = 4,
        n_horizons = 4,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce_loss  = nn.BCELoss()
    mse_loss  = nn.MSELoss()
    iv_weight = 0.5

    # Convert to tensors
    Xt  = torch.from_numpy(X_train)
    Xv  = torch.from_numpy(X_val)
    ydt = torch.from_numpy(yd_train)
    ydv = torch.from_numpy(yd_val)
    yit = torch.from_numpy(yi_train)
    yiv = torch.from_numpy(yi_val)

    best_val_loss = float("inf")
    best_state    = None          # will hold best model weights
    patience_counter = 0
    patience = 15

    for epoch in range(epochs):
        # ── Train ───────────────────────────────────────────────────
        model.train()
        perm = torch.randperm(len(Xt))
        epoch_loss = 0.0
        n_batches  = 0

        for start in range(0, len(Xt), batch_size):
            idx = perm[start : start + batch_size]
            xb  = Xt[idx]
            ydb = ydt[idx]
            yib = yit[idx]

            optimizer.zero_grad()
            dir_pred, iv_pred = model(xb)
            loss = bce_loss(dir_pred, ydb) + iv_weight * mse_loss(iv_pred, yib)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1

        avg_train = epoch_loss / max(n_batches, 1)

        # ── Validate ────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            vd, vi = model(Xv)
            val_loss = (bce_loss(vd, ydv) + iv_weight * mse_loss(vi, yiv)).item()

        if epoch % 10 == 0:
            logger.info(f"  Epoch {epoch:3d}/{epochs}  train={avg_train:.4f}  "
                        f"val={val_loss:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best weights
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)

    save_path = DEFAULT_DIR / "attn_tcn.pt"
    torch.save(model.state_dict(), save_path)
    logger.success(f"AttentionTCN saved → {save_path}")
    logger.info(f"  Best val loss: {best_val_loss:.4f}  "
                f"n_features={n_features}")


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 4: EXECUTION MODELS (CatBoost + ConformalLGBM + Calibration + HMM)
# ═══════════════════════════════════════════════════════════════════════════

def train_execution_models(
    meta_df:  pd.DataFrame,
    grids:    list[np.ndarray],
) -> None:
    """
    Train all execution models:
        1. CatBoostBarrierModel
        2. QuantileLGBM + ConformalQuantileLGBM
        3. IsotonicCalibrator
        4. HMMRegimeDetector
    """
    from models.ml_engine import (
        CatBoostBarrierModel, QuantileLGBMModel, ConformalQuantileLGBM,
        IsotonicCalibrator, HMMRegimeDetector,
    )

    logger.info("Phase 4: Training execution models...")

    df = meta_df.copy().sort_values("trade_date").reset_index(drop=True)

    # ── Build shared feature matrix ─────────────────────────────────
    X = build_feature_matrix(meta_df)  # (n, 10)

    # Append CNN outputs
    from options.volatility_cnn import VolatilityCNNInference, CNN_MODEL_PATH
    cnn = VolatilityCNNInference()
    cnn.load(CNN_MODEL_PATH)

    fear_scores = []
    skew_dirs   = []
    for g in grids:
        result = cnn.predict(g)
        fear_scores.append(result["fear_score"])
        skew_dirs.append(result["skew_dir"])

    X = np.hstack([X, np.column_stack([fear_scores, skew_dirs])]).astype(np.float32)
    logger.info(f"  Feature matrix: {X.shape}")

    n = len(X)
    split_idx = int(0.8 * n)

    # ── 1. CatBoost Barrier ─────────────────────────────────────────
    logger.info("  Training CatBoostBarrierModel...")
    y_barrier = df["barrier_label"].values[:n]

    X_train, X_val = X[:split_idx], X[split_idx:]
    yb_train, yb_val = y_barrier[:split_idx], y_barrier[split_idx:]

    # Check class balance
    classes, counts = np.unique(yb_train, return_counts=True)
    logger.info(f"    Class balance: {dict(zip(classes, counts))}")

    catboost = CatBoostBarrierModel(iterations=800, learning_rate=0.05, depth=6)
    catboost.fit(X_train, yb_train, X_val, yb_val)
    catboost.save(DEFAULT_DIR)

    # ── 2. Isotonic Calibration on CatBoost ─────────────────────────
    logger.info("  Calibrating CatBoost with IsotonicRegression...")
    cal_proba = catboost.predict_proba(X_val)
    cal_p_upper = cal_proba[:, 2]  # P(upper barrier hit)
    # Binary label: did upper barrier actually hit?
    cal_y_binary = (yb_val == 2).astype(float)

    iso_cal = IsotonicCalibrator("catboost")
    iso_cal.fit(cal_p_upper, cal_y_binary)
    iso_cal.save(DEFAULT_DIR)

    # ── 3. QuantileLGBM + Conformal ─────────────────────────────────
    # FIX: 3-way split to prevent data reuse between LGBM early-stopping
    # and conformal calibration. Calibration MUST use data never seen
    # during fit() or eval_set, otherwise coverage guarantees are invalid.
    #
    # Split:  [fit 60%] [early_stop 20%] [conformal_cal 20%] | [val 20%]
    #         ^^^^^^^^ X_train ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    logger.info("  Training QuantileLGBM (price envelope)...")
    y_fwd = df["fwd_ret_1d"].fillna(0).values[:n].astype(np.float32)

    yf_train, yf_val = y_fwd[:split_idx], y_fwd[split_idx:]

    # 3-way split of training data
    fit_end = int(0.6 * split_idx)
    es_end  = int(0.8 * split_idx)
    X_fit      = X_train[:fit_end]
    X_es       = X_train[fit_end:es_end]   # early-stopping only
    X_conf_cal = X_train[es_end:]          # conformal calibration only
    yf_fit      = yf_train[:fit_end]
    yf_es       = yf_train[fit_end:es_end]
    yf_conf_cal = yf_train[es_end:]

    logger.info(f"    LGBM splits: fit={len(X_fit)} early_stop={len(X_es)} "
                f"conformal_cal={len(X_conf_cal)} val={len(X_val)}")

    qlgbm = QuantileLGBMModel(
        alpha_lo     = 0.10,
        alpha_hi     = 0.90,
        n_estimators = 500,
        learning_rate = 0.05,
    )
    qlgbm.fit(X_fit, yf_fit, X_val=X_es, y_val=yf_es)  # early-stop on X_es

    conformal = ConformalQuantileLGBM(qlgbm)
    conformal.calibrate(X_conf_cal, yf_conf_cal, coverage=0.80)  # calibrate on unseen data

    # Verify coverage on truly held-out val set
    lo_val, hi_val = conformal.predict(X_val)
    coverage = np.mean((yf_val >= lo_val) & (yf_val <= hi_val))
    logger.info(f"    Conformal coverage on val: {coverage:.1%} (target: 80%)")

    conformal.save(DEFAULT_DIR)

    # ── 4. HMM Regime Detector ──────────────────────────────────────
    # FIX: Train HMM only on TRAINING data, not full dataset.
    # Also use expanding max for IV normalization to prevent lookahead.
    logger.info("  Training HMMRegimeDetector...")

    # Use only training split for HMM
    X_hmm = X_train  # not X (which includes val data)
    ret_1d_hmm  = X_hmm[:, 3]  # from feature matrix
    rv_5d_hmm   = X_hmm[:, 5]
    # FIX: Expanding max avoids global-max lookahead
    iv_train    = X_hmm[:, 1]
    iv_expanding_max = pd.Series(iv_train).expanding(min_periods=1).max().values
    iv_norm = iv_train / np.maximum(iv_expanding_max, 0.01)

    hmm_obs = np.column_stack([ret_1d_hmm, rv_5d_hmm, iv_norm])
    hmm_obs = np.nan_to_num(hmm_obs, nan=0.0, posinf=0.0, neginf=0.0)

    # Only fit on data where realised vol is non-zero
    valid_mask = np.all(np.isfinite(hmm_obs), axis=1) & (hmm_obs[:, 1] > 0)
    hmm_obs_valid = hmm_obs[valid_mask]

    if len(hmm_obs_valid) >= 100:
        hmm = HMMRegimeDetector(n_states=3, n_iter=200)
        hmm.fit(hmm_obs_valid)
        hmm.save(DEFAULT_DIR)
    else:
        logger.warning(f"  HMM: only {len(hmm_obs_valid)} valid obs — skipping")

    logger.success("Phase 4 complete — all execution models saved")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def check_status():
    """Check bhavcopy DB readiness."""
    if not DB_PATH.exists():
        print(f"❌ Bhavcopy DB not found: {DB_PATH}")
        print(f"   Run: python -m data.bhavcopy --backfill")
        return False

    con = sqlite3.connect(str(DB_PATH))
    try:
        count  = pd.read_sql("SELECT COUNT(DISTINCT trade_date) as n FROM fo_oi WHERE symbol='NIFTY'", con)
        n_days = int(count.iloc[0]["n"])
        dates  = pd.read_sql(
            "SELECT MIN(trade_date) as first, MAX(trade_date) as last FROM fo_oi WHERE symbol='NIFTY'", con
        )
    finally:
        con.close()

    first = dates.iloc[0]["first"]
    last  = dates.iloc[0]["last"]

    print(f"Bhavcopy DB: {DB_PATH}")
    print(f"  NIFTY F&O days: {n_days}")
    print(f"  Range: {first} → {last}")

    if n_days < 100:
        print(f"  ⚠️  Need ≥200 days for reliable training (have {n_days})")
        print(f"  Run: python -m data.bhavcopy --backfill")
        return False

    print(f"  ✅ Ready for training")
    return True


def run_pipeline(skip_tcn: bool = False, cnn_epochs: int = 50, tcn_epochs: int = 80):
    """Run the complete 4-phase training pipeline."""

    print("\n" + "═" * 70)
    print("  ALPHAYANTRA v9 — OPTIONS MODEL TRAINING PIPELINE")
    print("═" * 70)

    # ── Check prerequisites ─────────────────────────────────────────
    if not check_status():
        sys.exit(1)

    # ── Phase 1: Build 3D data ──────────────────────────────────────
    print("\n" + "─" * 70)
    print("PHASE 1: Building 3D IV Grids from Bhavcopy...")
    print("─" * 70)

    meta_df, grids = build_daily_iv_grids(symbol="NIFTY")

    if len(grids) < 50:
        logger.error(f"Only {len(grids)} grids built — need ≥50 for training. "
                     "Run more bhavcopy backfill.")
        sys.exit(1)

    logger.info(f"Grid shapes: {grids[0].shape}  (expected (4,5))")
    assert grids[0].shape == (4, 5), f"Grid shape mismatch: {grids[0].shape}"

    # ── Generate targets ────────────────────────────────────────────
    logger.info("Generating forward targets...")
    meta_df = build_targets(meta_df)

    valid_mask = meta_df["fwd_ret_1d"].notna()
    n_valid    = valid_mask.sum()
    logger.info(f"  Valid samples (with fwd targets): {n_valid} / {len(meta_df)}")

    # Trim grids and meta_df to valid rows
    valid_indices = meta_df.index[valid_mask].tolist()
    meta_df = meta_df.loc[valid_mask].reset_index(drop=True)
    grids   = [grids[i] for i in valid_indices if i < len(grids)]
    # Ensure same length
    min_len = min(len(meta_df), len(grids))
    meta_df = meta_df.iloc[:min_len]
    grids   = grids[:min_len]

    logger.info(f"  Final dataset: {len(meta_df)} samples, {len(grids)} grids")

    # ── Phase 2: CNN ────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("PHASE 2: Training VolatilityCNN...")
    print("─" * 70)
    train_volatility_cnn(grids, epochs=cnn_epochs)

    # ── Phase 3: AttentionTCN ───────────────────────────────────────
    if not skip_tcn:
        print("\n" + "─" * 70)
        print("PHASE 3: Training AttentionTCN...")
        print("─" * 70)
        train_attention_tcn(meta_df, grids, epochs=tcn_epochs)
    else:
        print("\n  Phase 3 skipped (--skip-tcn)")

    # ── Phase 4: Execution models ───────────────────────────────────
    print("\n" + "─" * 70)
    print("PHASE 4: Training Execution Models...")
    print("─" * 70)
    train_execution_models(meta_df, grids)

    # ── Final verification ──────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  VERIFICATION")
    print("═" * 70)

    expected = [
        MODEL_DIR / "vol_cnn.pt",
        DEFAULT_DIR / "catboost_barrier.cbm",
        DEFAULT_DIR / "qlgbm_lo.pkl",
        DEFAULT_DIR / "qlgbm_hi.pkl",
        DEFAULT_DIR / "conformal_meta.pkl",
        DEFAULT_DIR / "iso_cal_catboost.pkl",
        DEFAULT_DIR / "hmm_regime.pkl",
    ]
    if not skip_tcn:
        expected.append(DEFAULT_DIR / "attn_tcn.pt")

    all_ok = True
    for p in expected:
        exists = p.exists()
        icon   = "✅" if exists else "❌"
        size   = f"({p.stat().st_size / 1024:.1f} KB)" if exists else "(missing)"
        print(f"  {icon} {p.name:30s} {size}")
        if not exists:
            all_ok = False

    if all_ok:
        print(f"\n  ✅ ALL MODELS SAVED SUCCESSFULLY")
        print(f"  Run: python run.py --options")
        print(f"  All models will show ✅ loaded")
    else:
        print(f"\n  ⚠️  Some models missing — check logs above")


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="AlphaYantra v9 — Train all options ML models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python train_options.py                # full pipeline
    python train_options.py --skip-tcn     # skip AttentionTCN (faster)
    python train_options.py --status       # check bhavcopy DB readiness
    python train_options.py --cnn-epochs 100 --tcn-epochs 120
"""
    )
    p.add_argument("--status",     action="store_true",  help="Check bhavcopy DB readiness")
    p.add_argument("--skip-tcn",   action="store_true",  help="Skip AttentionTCN training")
    p.add_argument("--cnn-epochs", type=int, default=50, help="VolatilityCNN training epochs")
    p.add_argument("--tcn-epochs", type=int, default=80, help="AttentionTCN training epochs")

    args = p.parse_args()

    if args.status:
        check_status()
    else:
        run_pipeline(
            skip_tcn   = args.skip_tcn,
            cnn_epochs = args.cnn_epochs,
            tcn_epochs = args.tcn_epochs,
        )
