"""
run.py  — AlphaYantra v9 entry point
──────────────────────────────────────────────────────────────────────
CLEAN ROUTING — mutually exclusive modes:

  python run.py --terminal           GPU dashboard (DearPyGui)
  python run.py --headless           FastAPI backend only (cloud)
  python run.py --train              Full retrain (all v9 models)
  python run.py --fast-train         RF + XGB + AttentionTCN only
  python run.py --backfill           Download Bhavcopy history
  python run.py --demo               Quick signal demo
  python run.py --check              Check all dependencies
  python run.py --options            Start v9 options execution loop
                                     (feed → ML → engine → drift monitor)

v9 Options Execution Loop (--options):
  1. BaseOptionsFeed (simulation / Shoonya / Dhan)  →  15-min bars
  2. OptionsChain + compute_gex()
  3. VolatilityCNN  (fear_score, skew_dir)
  4. AttentionTCN   (multi-horizon direction probs, ΔIV)
  5. CatBoostBarrier + IsotonicCalibrator
  6. ConformalQuantileLGBM  (price envelope)
  7. HMMRegimeDetector      (regime state)
  8. MetaLearner            (master_direction, confidence)
  9. ExecutionEngine        (Greek limits → CVaR size → MidPegSniper)
  10. DriftMonitor daemon   (PSI + Brier + infra circuit breaker)

Governance:
  Starts in PAPER_ONLY mode by default.
  Set "execution_mode": "LIVE" in risk/config.json to enable live trading.
"""

import sys
import os
import json
import time
import argparse
import threading
import subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

IST = ZoneInfo("Asia/Kolkata")


# ── SQLite WAL mode helper ──────────────────────────────────────────────────

def _enable_wal(db_path: str = "data/bhavcopy.db"):
    db = Path(db_path)
    if not db.exists():
        return
    try:
        import sqlite3
        con = sqlite3.connect(str(db))
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        con.commit()
        con.close()
        print(f"  SQLite WAL mode enabled: {db_path}")
    except Exception as e:
        print(f"  WAL mode skipped: {e}")


# ── Dependency check ────────────────────────────────────────────────────────

def check_dependencies(mode: str = "all") -> bool:
    print("Checking dependencies...")
    required = [
        ("pandas",   "pandas"),
        ("numpy",    "numpy"),
        ("yfinance", "yfinance"),
        ("ta",       "ta"),
        ("sklearn",  "scikit-learn"),
        ("xgboost",  "xgboost"),
        ("lightgbm", "lightgbm"),
        ("torch",    "torch"),
        ("loguru",   "loguru"),
        ("requests", "requests"),
        ("schedule", "schedule"),
        ("psutil",   "psutil"),
    ]
    v9_extras = [
        ("catboost",     "catboost"),
        ("hmmlearn",     "hmmlearn"),
        ("pyotp",        "pyotp"),
    ]
    headless_extras = [
        ("fastapi",    "fastapi"),
        ("uvicorn",    "uvicorn"),
        ("websockets", "websockets"),
        ("pydantic",   "pydantic"),
    ]
    terminal_extras = [
        ("dearpygui", "dearpygui"),
    ]
    optional = [
        ("transformers",   "transformers"),
        ("vaderSentiment", "vaderSentiment"),
        ("dotenv",         "python-dotenv"),
        ("feedparser",     "feedparser"),
    ]

    if mode in ("all", "headless", "options"):
        required += headless_extras
    if mode in ("all", "terminal"):
        required += terminal_extras
    if mode in ("all", "options", "train"):
        required += v9_extras

    missing = []
    for mod, pkg in required:
        try:
            __import__(mod)
            print(f"  ✅  {pkg}")
        except ImportError:
            print(f"  ❌  {pkg}  MISSING")
            missing.append(pkg)
    for mod, pkg in optional:
        try:
            __import__(mod)
            print(f"  ✅  {pkg}  (optional)")
        except ImportError:
            print(f"  ⚪  {pkg}  (optional — not installed)")

    if missing:
        print(f"\nInstall missing:  pip install {' '.join(missing)}")
        return False
    print("\nAll required packages present ✅")
    return True


# ── Main entry points ────────────────────────────────────────────────────────

def start_terminal(args):
    _enable_wal()
    from terminal import main as terminal_main
    print("\n⟡ AlphaYantra v9 GPU Terminal starting...")
    print("  Press SPACE to activate kill switch")
    print("  Press ESC  to deactivate kill switch")
    print("  Close window to exit\n")

    new_argv = [sys.argv[0]]
    if args.paper:
        new_argv.append("--paper")
    if args.universe:
        new_argv += ["--universe", args.universe]
    if args.no_ml:
        new_argv.append("--no-ml")
    if args.no_sentiment:
        new_argv.append("--no-sentiment")
    sys.argv = new_argv
    terminal_main()


def start_headless(args):
    _enable_wal()
    if not Path(".env").exists():
        Path(".env").write_text("TELEGRAM_BOT_TOKEN=\nTELEGRAM_CHAT_ID=\n")
        print("Created .env — add Telegram credentials to enable alerts")

    host = getattr(args, "host", "0.0.0.0")
    port = getattr(args, "port", 8000)
    print(f"\n⟡ AlphaYantra headless server starting...")
    print(f"  Dashboard:  http://{host}:{port}/dashboard")
    print(f"  API docs:   http://{host}:{port}/docs")
    print(f"  Press Ctrl+C to stop\n")

    reload_flag = getattr(args, "reload", False)
    cmd = [sys.executable, "-m", "uvicorn", "api.main:app", "--host", host, "--port", str(port)]
    if reload_flag:
        cmd.append("--reload")
    subprocess.run(cmd)


def train_model(skip_tcn: bool = False):
    from data.fetcher import fetch_universe
    from strategies.indicators import compute_indicators, IndicatorConfig
    from models.ml_engine import AlphaYantraML

    mode = "RF + XGB only (fast)" if skip_tcn else "RF + XGB + TCN (full)"
    print(f"\nTraining: {mode}")

    stock_data = fetch_universe("nifty500", period="15y")
    print(f"  {len(stock_data)} stocks fetched")

    cfg, processed = IndicatorConfig(), {}
    for i, (t, df) in enumerate(stock_data.items()):
        try:
            processed[t] = compute_indicators(df, cfg)
        except Exception:
            pass
        if i % 50 == 0 and i > 0:
            print(f"  {i}/{len(stock_data)} indicators computed...")

    model   = AlphaYantraML("default")
    metrics = model.train(
        all_stock_dfs   = processed,
        n_cv_folds      = 4,
        skip_tcn        = skip_tcn,
        tcn_max_samples = 72_000,
        tcn_epochs      = 100,
    )
    print(f"\nTraining complete! ✅")
    print(f"  Ensemble AUC:     {metrics.get('ensemble_auc', 'N/A')}")
    print(f"  Walk-Forward AUC: {metrics.get('cv_mean_auc', 'N/A')} ± {metrics.get('cv_std_auc', 'N/A')}")


def backfill_bhavcopy():
    _enable_wal()
    from data.bhavcopy import BhavcopyScraper
    import datetime as dt
    print("\nBhavcopy backfill — downloading NSE F&O history (2015 → today)")
    s = BhavcopyScraper()
    n = s.download_range("2015-01-01", dt.date.today().isoformat())
    print(f"\nDone: {n} days stored in data/bhavcopy.db")


def run_demo():
    from data.fetcher import fetch_ohlcv
    from strategies.indicators import compute_indicators, compute_signal_score, IndicatorConfig
    from options.chain import OptionsChain
    from feed.live_feed import QuoteFetcher

    print("\n=== DEMO: RELIANCE signal + NIFTY options ===")
    df  = fetch_ohlcv("RELIANCE", period="2y")
    cfg = IndicatorConfig()
    df  = compute_indicators(df, cfg)
    sig = compute_signal_score(df.iloc[-1], cfg)
    print(f"RELIANCE: {sig['signal']}  Score: {sig['score']}/100")

    try:
        q = QuoteFetcher().get_index_quote("NIFTY 50")
        if q:
            print(f"NIFTY 50: {q['ltp']:,.2f}  ({q['change_pct']:+.2f}%)")
    except Exception as e:
        print(f"Live quote: {e}")

    try:
        c = OptionsChain().get_chain("NIFTY", num_strikes=5)
        if c:
            print(f"NIFTY Options — PCR: {c.pcr:.2f} ({c.sentiment})   MaxPain: {c.max_pain:,.0f}")
    except Exception as e:
        print(f"Options chain: {e}")

    print("\nLaunch terminal: python run.py --terminal")


# ════════════════════════════════════════════════════════════════════════════════
# v9 OPTIONS EXECUTION LOOP
# ════════════════════════════════════════════════════════════════════════════════

class AlphaYantraV9Engine:
    """
    The complete v9 real-time options execution pipeline.

    Startup sequence:
      1. Load all saved ML models (or initialise untrained stubs)
      2. Start WebSocket feed (or simulation)
      3. Every 15-min bar close:
            a. Fetch live options chain (GEX, vol grid)
            b. Run VolatilityCNN → fear_score, skew_dir
            c. Run AttentionTCN → direction_probs, iv_delta
            d. Run CatBoostBarrier → P_upper, P_lower, P_timeout
            e. IsotonicCalibrator → calibrated_prob
            f. ConformalLGBM → q10_price, q90_price
            g. HMMRegimeDetector → hmm_state
            h. MetaLearner → master_direction, confidence
            i. HeavyweightDivergence breadth veto
            j. ExecutionEngine → order (paper or live)
      4. DriftMonitor (daemon thread) — circuit breaker
    """

    def __init__(
        self,
        symbol:           str   = "NIFTY",
        portfolio_equity: float = 1_000_000,
        broker:           str   = "simulation",
        broker_kwargs:    dict  = None,
    ):
        self.symbol           = symbol
        self.portfolio_equity = portfolio_equity
        self.broker           = broker
        self.broker_kwargs    = broker_kwargs or {}
        self._running         = False

        print(f"\n⟡ AlphaYantra v9 Options Engine initialising...")
        print(f"  Symbol:   {symbol}")
        print(f"  Equity:   ₹{portfolio_equity:,.0f}")
        print(f"  Broker:   {broker}")

        self._init_components()

    def _init_components(self):
        """Initialise all v9 components."""
        from queue import Queue

        # ── Feed layer ───────────────────────────────────────────────────────
        from feed.websocket_feed import create_feed
        self.tick_queue = Queue(maxsize=2000)
        self.ws_feed    = create_feed(
            broker=self.broker,
            symbols=[self.symbol, "BANKNIFTY"],
            tick_queue=self.tick_queue,
            # NOTE: Do NOT pass on_bar_close here.
            # LiveFeed._wire_ws_feed() routes ws_feed bars → CandleBuilder
            # → CandleBuilder.on_bar_close → _on_bar_close.
            # Setting it here too would cause DUPLICATE pipeline runs.
            **self.broker_kwargs,
        )

        from feed.live_feed import LiveFeed
        self.live_feed = LiveFeed(
            watchlist=[self.symbol, "RELIANCE", "HDFCBANK", "ICICIBANK"],
            ws_feed=self.ws_feed,           # <-- wires 15-min bars
            on_bar_close=self._on_bar_close,
        )

        # ── Options chain ────────────────────────────────────────────────────
        from options.chain import OptionsChain, HeavyweightDivergence
        self.chain_client = OptionsChain()
        self.hwd          = HeavyweightDivergence()

        # ── Vol surface CNN ──────────────────────────────────────────────────
        from options.volatility_cnn import VolatilityCNNInference
        self.cnn = VolatilityCNNInference()
        self.cnn.load()   # loads saved weights if available

        # ── ML models ────────────────────────────────────────────────────────
        from models.ml_engine import (
            AttentionTCNModel, CatBoostBarrierModel,
            IsotonicCalibrator, ConformalQuantileLGBM, QuantileLGBMModel,
            HMMRegimeDetector, MetaLearner,
        )
        model_dir = Path("models/saved/default")

        # AttentionTCN
        self.attn_tcn_model = None
        try:
            import torch
            from models.ml_engine import AlphaYantraML
            base = AlphaYantraML("default")
            if (model_dir / "attn_tcn.pt").exists():
                n_feat = 12   # Updated to 12 features for options specifically
                self.attn_tcn_model = AttentionTCNModel(n_features=n_feat)
                self.attn_tcn_model.load_state_dict(
                    torch.load(model_dir / "attn_tcn.pt", map_location="cpu")
                )
                self.attn_tcn_model.eval()
                print("  AttentionTCN ✅ loaded")
            else:
                print("  AttentionTCN ⚪ not trained yet (will use fallback probs)")
        except Exception as e:
            print(f"  AttentionTCN ⚠️  {e}")

        # CatBoost
        self.catboost_model = CatBoostBarrierModel()
        try:
            self.catboost_model.load(model_dir)
            print("  CatBoostBarrier ✅ loaded")
        except Exception:
            print("  CatBoostBarrier ⚪ not trained yet (will use fallback probs)")

        # Isotonic calibrator
        self.calibrator = IsotonicCalibrator("catboost")
        try:
            self.calibrator.load(model_dir)
            print("  IsotonicCalibrator ✅ loaded")
        except Exception:
            print("  IsotonicCalibrator ⚪ not fitted (raw probs will pass through)")

        # Conformal LightGBM
        self.conformal_lgbm = None
        try:
            qlgbm = QuantileLGBMModel()
            from models.ml_engine import ConformalQuantileLGBM
            self.conformal_lgbm = ConformalQuantileLGBM(qlgbm)
            self.conformal_lgbm.load(model_dir)
            print("  ConformalLGBM ✅ loaded")
        except Exception:
            print("  ConformalLGBM ⚪ not trained yet (price bounds will use ATR)")

        # HMM regime
        self.hmm = HMMRegimeDetector(n_states=3)
        try:
            self.hmm = HMMRegimeDetector.load(model_dir)
            print("  HMMRegimeDetector ✅ loaded")
        except Exception:
            print("  HMMRegimeDetector ⚪ not fitted (defaulting to state 0)")

        # MetaLearner
        self.meta_learner = MetaLearner()
        try:
            self.meta_learner.load(model_dir)
            print("  MetaLearner ✅ loaded")
        except Exception:
            print("  MetaLearner ⚪ not fitted (will use simple average)")

        # ── Execution engine ─────────────────────────────────────────────────
        from options.options_engine import ExecutionEngine
        self.exec_engine = ExecutionEngine(
            portfolio_equity=self.portfolio_equity,
            symbol=self.symbol,
        )
        print(f"  ExecutionEngine ✅  state={self.exec_engine.state}")

        # ── Drift monitor ────────────────────────────────────────────────────
        from monitor.drift_monitor import DriftMonitor
        # Reference features: use empty dicts until training data is available
        ref_features = {}
        self.drift_monitor = DriftMonitor(
            engine=self.exec_engine,
            ref_features=ref_features,
            check_interval=60,
            on_circuit_break=self._on_circuit_break,
            on_circuit_resume=self._on_circuit_resume,
        )

        # ── Intraday state ───────────────────────────────────────────────────
        self._last_iv     = 0.0
        self._hmm_state   = 0
        self._bar_count   = 0

        print("\n  All components initialised ✅")

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_bar_close(self, bar: dict):
        """
        Called on EVERY 15-min bar close (from WebSocket or NSE polling).
        Runs the full inference → execution pipeline.
        """
        try:
            symbol = (bar.get("symbol") or "").upper() or self.symbol
            # Only run the full pipeline for our primary trading symbol
            if symbol != self.symbol.upper():
                return

            self._bar_count += 1
            ts     = bar.get("datetime", datetime.now(IST).isoformat())
            close  = float(bar.get("Close", 0) or 0)

            print(f"\n[{ts}] Bar #{self._bar_count}  {symbol}  Close={close:.2f}")

            # ── Feed drift monitor latency tracking ──────────────────────────
            self.drift_monitor.on_tick()

            # ── Step 1: Live options chain ───────────────────────────────────
            chain = self.chain_client.get_chain(self.symbol)
            if not chain:
                print("  ⚠️  Chain unavailable — skipping bar")
                return

            # ── Step 2: GEX + Vol Grid ───────────────────────────────────────
            from options.chain import compute_gex, build_volatility_grid, gex_signal, grid_to_features
            gex       = compute_gex(chain, self.symbol)
            gex_sig   = gex_signal(gex)
            vol_grid  = build_volatility_grid(chain)
            grid_feat = grid_to_features(vol_grid)

            print(f"  GEX={gex/1e9:.2f}B ({gex_sig})  "
                  f"ATM_IV={grid_feat.get('vol_grid_atm_iv', 0):.1%}")

            # ── Step 3: Vol Surface CNN ──────────────────────────────────────
            cnn_result = self.cnn.predict(vol_grid)
            fear_score = cnn_result["fear_score"]
            skew_dir   = cnn_result["skew_dir"]
            print(f"  CNN: fear={fear_score:.3f}  skew_dir={skew_dir:+.3f}  "
                  f"regime={cnn_result['regime']}")

            # ── Step 4: IV spike detection → drift monitor ───────────────────
            current_iv = grid_feat.get("vol_grid_atm_iv", 0.0)
            delta_iv   = current_iv - self._last_iv
            if abs(delta_iv) > 0.03:
                self.drift_monitor.on_iv_spike(delta_iv)
            self._last_iv = current_iv

            # ── Step 5: AttentionTCN (multi-horizon direction + ΔIV) ─────────
            import numpy as np
            direction_probs = np.array([0.5, 0.5, 0.5, 0.5])   # fallback
            iv_delta        = 0.0

            if self.attn_tcn_model is not None:
                try:
                    import torch
                    from models.ml_engine import attn_tcn_predict_batched
                    candles_df = self.live_feed.get_candles(self.symbol)
                    if len(candles_df) >= 30:
                        from models.ml_engine import AlphaYantraML
                        X_scaled = self._build_tcn_features(candles_df, grid_feat, cnn_result, chain)
                        if X_scaled is not None and len(X_scaled) >= 30:
                            dp, iv_arr, _ = attn_tcn_predict_batched(
                                self.attn_tcn_model, X_scaled, seq_len=30, batch_size=1
                            )
                            if len(dp) > 0:
                                direction_probs = dp[-1]
                                iv_delta        = float(iv_arr[-1]) if len(iv_arr) > 0 else 0.0
                except Exception as e:
                    print(f"  ⚠️  AttentionTCN error: {e}")

            print(f"  TCN: P_30m={direction_probs[0]:.3f}  P_2h={direction_probs[1]:.3f}  "
                  f"ΔIV={iv_delta:+.4f}")

            # ── Step 6: CatBoost barrier probabilities ───────────────────────
            catboost_p_upper = 0.5   # fallback
            if self.catboost_model.model is not None:
                try:
                    from models.ml_engine import AlphaYantraML
                    feat_vec = self._build_catboost_features(chain, grid_feat, fear_score)
                    if feat_vec is not None:
                        proba = self.catboost_model.predict_proba(feat_vec.reshape(1, -1))
                        catboost_p_upper = float(proba[0, 2])   # P_upper = index 2
                except Exception as e:
                    print(f"  ⚠️  CatBoost error: {e}")

            # ── Step 7: Isotonic calibration ─────────────────────────────────
            try:
                cal_prob = float(self.calibrator.predict(
                    np.array([catboost_p_upper])
                )[0])
            except Exception:
                cal_prob = catboost_p_upper

            # ── Step 8: Conformal price bounds ───────────────────────────────
            spot = chain.spot_price
            atr_approx = spot * 0.015   # fallback ATR (1.5% of spot)
            q10_price = spot - 2 * atr_approx
            q90_price = spot + 2 * atr_approx

            if self.conformal_lgbm is not None:
                try:
                    feat_vec = self._build_lgbm_features(chain, grid_feat)
                    if feat_vec is not None:
                        lo, hi  = self.conformal_lgbm.predict(feat_vec.reshape(1, -1))
                        q10_price = float(lo[0])
                        q90_price = float(hi[0])
                except Exception as e:
                    print(f"  ⚠️  ConformalLGBM error: {e}")

            print(f"  Envelope: [{q10_price:.0f}, {q90_price:.0f}]  "
                  f"cal_prob={cal_prob:.3f}")

            # ── Step 9: HMM regime state ─────────────────────────────────────
            old_hmm_state = self._hmm_state
            try:
                candles_df = self.live_feed.get_candles(self.symbol)
                if len(candles_df) >= 10:
                    hmm_obs = self._build_hmm_obs(candles_df)
                    if hmm_obs is not None:
                        self._hmm_state = self.hmm.predict(hmm_obs)
            except Exception as e:
                print(f"  ⚠️  HMM error: {e}")

            if old_hmm_state != self._hmm_state:
                from monitor.drift_monitor import DriftMonitor
                self.drift_monitor.on_hmm_shift(old_hmm_state, self._hmm_state)

            regime_name = self.hmm.get_regime_name(self._hmm_state)
            print(f"  HMM regime: {regime_name} (state {self._hmm_state})")

            # ── Step 10: MetaLearner ──────────────────────────────────────────
            meta_result = self.meta_learner.predict(
                catboost_p_upper_cal = cal_prob,
                tcn_p_30m_cal        = float(direction_probs[0]),
                lgbm_q90             = (q90_price - spot) / spot,
                lgbm_q10             = (q10_price - spot) / spot,
                cnn_fear_score       = fear_score,
                cnn_skew_dir         = skew_dir,
                hmm_state            = self._hmm_state,
            )
            print(f"  MetaLearner: {meta_result['master_direction']}  "
                  f"prob={meta_result['master_prob']:.3f}  "
                  f"conf={meta_result['confidence']:.0f}%")

            # ── Step 11: Heavyweight divergence veto ──────────────────────────
            # Update heavyweight quotes from live_feed
            for hw in ["RELIANCE", "HDFCBANK", "ICICIBANK"]:
                q = self.live_feed.get_quote(hw)
                if q:
                    self.hwd.update_quote(hw, float(q.get("ltp", 0) or 0))

            veto_result = self.hwd.check(meta_result["master_direction"])
            if veto_result["veto"]:
                print(f"  🚫 HeavyweightDivergence VETO: {veto_result['reason']}")
                return

            print(f"  ✅ Breadth confirmed: {veto_result['reason']}")

            # ── Step 12: Execution engine ────────────────────────────────────
            exec_result = self.exec_engine.execute(
                meta_decision    = meta_result,
                direction_probs  = direction_probs,
                q10_price        = q10_price,
                q90_price        = q90_price,
                calibrated_prob  = cal_prob,
            )

            status = exec_result.get("status", "UNKNOWN")
            icons  = {"PAPER_FILLED": "📄✅", "LIVE_FILLED": "🟢✅", "HOLD": "⏸️",
                      "HALTED": "🔴", "GREEKS_REJECTED": "⚠️", "EV_NEGATIVE": "📉"}
            icon   = icons.get(status, "❓")
            print(f"  {icon} Execution: {status}")
            if exec_result.get("selected_strike"):
                s = exec_result["selected_strike"]
                print(f"     Strike: {s.get('opt_type')} {s.get('strike'):.0f}  "
                      f"Lots: {exec_result.get('lots_sized')}  "
                      f"Price: ₹{exec_result.get('price', 0):.2f}")
            if exec_result.get("portfolio"):
                p = exec_result["portfolio"]
                print(f"     Portfolio: {p['n_positions']} positions  "
                      f"PnL: ₹{p['total_pnl']:+,.0f}  "
                      f"δ={p['net_delta']:.1f}")

        except Exception as e:
            import traceback
            print(f"  ❌ Bar processing error: {e}")
            traceback.print_exc()

    def _on_circuit_break(self, reason: str):
        print(f"\n🔴 CIRCUIT BREAK: {reason}")
        print("   System reverted to PAPER_ONLY mode")

    def _on_circuit_resume(self):
        print(f"\n🟢 CIRCUIT RESUME: All drift metrics clean — requesting LIVE mode")

    # ── Feature builders ──────────────────────────────────────────────────────

    def _build_tcn_features(self, candles_df, grid_feat: dict, cnn_result: dict, chain):
        """
        Build the 12-dim feature matrix for AttentionTCN.
        Features: [spot_norm, iv, max_iv, ret_1d, ret_5d, rv_5d, rv_20d, 
                   iv_change_1d, iv_change_5d, pcr, fear, skew]
        """
        try:
            import numpy as np
            import pandas as pd
            
            close_prices = candles_df['Close'].values
            n = len(close_prices)
            
            # 25 bars ~ 1 trading day (15 min)
            ret_1d_series = pd.Series(close_prices).pct_change(25).fillna(0).values
            ret_5d_series = pd.Series(close_prices).pct_change(125).fillna(0).values
            
            ret_1bar = pd.Series(close_prices).pct_change(1).fillna(0)
            rv_5d = ret_1bar.rolling(125, min_periods=5).std().fillna(0).values * np.sqrt(252 * 25)
            rv_20d = ret_1bar.rolling(500, min_periods=20).std().fillna(0).values * np.sqrt(252 * 25)
            
            expanding_mean = pd.Series(close_prices).expanding(min_periods=1).mean().values
            spot_norm_series = close_prices / np.maximum(expanding_mean, 1.0)
            
            iv = grid_feat.get("vol_grid_atm_iv", 0.0)
            max_iv = grid_feat.get("vol_grid_max_iv", iv * 1.5)
            iv_change_1d = iv - self._last_iv
            iv_change_5d = iv_change_1d * 5  # Approximation
            
            features = np.zeros((n, 12), dtype=np.float32)
            features[:, 0] = spot_norm_series
            features[:, 1] = iv
            features[:, 2] = max_iv
            features[:, 3] = ret_1d_series
            features[:, 4] = ret_5d_series
            features[:, 5] = rv_5d
            features[:, 6] = rv_20d
            features[:, 7] = iv_change_1d
            features[:, 8] = iv_change_5d
            features[:, 9] = chain.pcr
            features[:, 10] = cnn_result.get("fear_score", 0.5)
            features[:, 11] = cnn_result.get("skew_dir", 0.0)
                
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            return features
        except Exception as e:
            print(f"  ⚠️  TCN Builder error: {e}")
            return None

    def _build_catboost_features(self, chain, grid_feat: dict, fear_score: float):
        """Minimal feature vector for CatBoost inference."""
        try:
            import numpy as np
            return np.array([
                chain.spot_price,
                chain.pcr,
                grid_feat.get("vol_grid_atm_iv", 0.0),
                grid_feat.get("vol_grid_skew_25d", 0.0),
                grid_feat.get("vol_grid_term_slope", 0.0),
                fear_score,
                self._last_iv,
                self._hmm_state,
            ], dtype=np.float32)
        except Exception:
            return None

    def _build_lgbm_features(self, chain, grid_feat: dict):
        """Minimal feature vector for LightGBM conformal price bounds."""
        try:
            import numpy as np
            return np.array([
                chain.spot_price,
                grid_feat.get("vol_grid_atm_iv", 0.0),
                grid_feat.get("vol_grid_skew_25d", 0.0),
                grid_feat.get("vol_grid_term_slope", 0.0),
                grid_feat.get("vol_grid_wing_vol", 0.0),
                chain.pcr,
                self._hmm_state,
            ], dtype=np.float32)
        except Exception:
            return None

    def _build_hmm_obs(self, candles_df):
        """Build HMM observation vector [ret_1d, realised_vol_5d, adx_norm]."""
        try:
            import numpy as np
            close = candles_df["Close"].values[-20:]
            if len(close) < 5:
                return None
            rets     = close[1:] / close[:-1] - 1
            ret_1d   = float(rets[-1])
            real_vol = float(rets[-min(5, len(rets)):].std() * (252 ** 0.5))
            adx_norm = 0.5   # fallback; replace with real ADX when available
            return np.array([[ret_1d, real_vol, adx_norm]] * 5)   # 5 obs for HMM
        except Exception:
            return None

    # ── Start / Stop ──────────────────────────────────────────────────────────

    def start(self):
        """Start all components and block until Ctrl+C."""
        self._running = True
        self.drift_monitor.start()
        self.live_feed.start()   # starts ws_feed internally

        print(f"\n⟡ Options execution loop RUNNING")
        print(f"  State:  {self.exec_engine.state}")
        print(f"  DriftMonitor: active")
        print(f"  Awaiting first 15-min bar close...")
        print(f"  Press Ctrl+C to stop\n")

        try:
            while self._running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n⟡ Stopping AlphaYantra v9...")
            self.stop()

    def stop(self):
        self._running = False
        self.live_feed.stop()
        self.drift_monitor.stop()
        print("  All components stopped ✅")
        print(f"  Final engine state: {self.exec_engine.state}")
        p = self.exec_engine.portfolio.summary()
        print(f"  Final portfolio: {p['n_positions']} positions  PnL: ₹{p['total_pnl']:+,.0f}")


def start_options_engine(args):
    """
    Entry point for --options mode.
    Starts the v9 real-time options execution loop.
    """
    broker        = getattr(args, "broker", "simulation")
    equity        = getattr(args, "equity", 1_000_000)
    symbol        = getattr(args, "symbol", "NIFTY")

    print(f"\n⟡ AlphaYantra v9 Options Engine")
    print(f"  Broker:   {broker}")
    print(f"  Symbol:   {symbol}")
    print(f"  Equity:   ₹{equity:,.0f}")
    print(f"  Mode:     {'LIVE (as per config.json)' if _is_live_mode() else 'PAPER_ONLY (safe default)'}")

    broker_kwargs = {}
    if broker != "simulation":
        # Load credentials from .env or environment variables
        import os
        broker_kwargs = {
            "user_id":     os.getenv("BROKER_USER_ID", ""),
            "password":    os.getenv("BROKER_PASSWORD", ""),
            "totp_secret": os.getenv("BROKER_TOTP_SECRET", ""),
            "api_key":     os.getenv("BROKER_API_KEY", ""),
            "vendor_code": os.getenv("BROKER_VENDOR_CODE", ""),
        }
        print(f"  Credentials loaded from environment variables")

    engine = AlphaYantraV9Engine(
        symbol=symbol,
        portfolio_equity=equity,
        broker=broker,
        broker_kwargs=broker_kwargs,
    )
    engine.start()


def _is_live_mode() -> bool:
    """Check if execution_mode == LIVE in risk/config.json."""
    try:
        cfg = json.loads(Path("risk/config.json").read_text())
        return cfg.get("execution_mode", "PAPER_ONLY") == "LIVE"
    except Exception:
        return False


# ────────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="AlphaYantra v9",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --terminal                     # GPU dashboard
  python run.py --terminal --paper             # GPU dashboard + paper trading
  python run.py --headless                     # FastAPI backend (cloud)
  python run.py --options                      # v9 options execution (simulation)
  python run.py --options --broker shoonya     # v9 options via Shoonya WS
  python run.py --options --broker simulation  # v9 options (dev/test)
  python run.py --train                        # Full model retraining
  python run.py --fast-train                   # Fast training (RF+XGB only)
  python run.py --backfill                     # Download Bhavcopy history
  python run.py --demo                         # Quick signal demo
  python run.py --check                        # Check all dependencies
""",
    )

    # ── Mode flags (mutually exclusive) ─────────────────────────────────────
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument("--terminal",   action="store_true",
                            help="Launch GPU DearPyGui dashboard")
    mode_group.add_argument("--headless",   action="store_true",
                            help="Launch FastAPI backend only")
    mode_group.add_argument("--options",    action="store_true",
                            help="v9 real-time options execution loop")
    mode_group.add_argument("--train",      action="store_true",
                            help="Full model training (RF + XGB + AttentionTCN)")
    mode_group.add_argument("--fast-train", action="store_true", dest="fast_train",
                            help="Fast training (RF + XGB only)")
    mode_group.add_argument("--backfill",   action="store_true",
                            help="Download Bhavcopy historical data")
    mode_group.add_argument("--demo",       action="store_true",
                            help="Quick signal demo")
    mode_group.add_argument("--check",      action="store_true",
                            help="Check all dependencies")

    # ── Terminal-specific options ─────────────────────────────────────────────
    p.add_argument("--paper",        action="store_true",
                   help="Enable paper trading auto-execution in terminal")
    p.add_argument("--universe",     default="nifty50",
                   choices=["nifty50", "nifty500", "midcap150"],
                   help="Stock universe for live scanning")
    p.add_argument("--no-ml",        action="store_true", dest="no_ml",
                   help="Skip ML inference (faster startup)")
    p.add_argument("--no-sentiment", action="store_true", dest="no_sentiment",
                   help="Skip FinBERT sentiment (saves ~500MB RAM)")

    # ── Headless-specific options ─────────────────────────────────────────────
    p.add_argument("--host",   default="0.0.0.0", help="API server host")
    p.add_argument("--port",   default=8000, type=int, help="API server port")
    p.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")

    # ── Options-engine-specific options ──────────────────────────────────────
    p.add_argument("--broker",  default="simulation",
                   choices=["simulation", "shoonya", "dhan"],
                   help="WebSocket broker for options feed (default: simulation)")
    p.add_argument("--symbol",  default="NIFTY",
                   choices=["NIFTY", "BANKNIFTY", "FINNIFTY"],
                   help="Index to trade options on (default: NIFTY)")
    p.add_argument("--equity",  default=1_000_000, type=float,
                   help="Portfolio equity in ₹ for position sizing (default: 10L)")

    args = p.parse_args()

    # ── Route to correct mode ──────────────────────────────────────────────────
    if args.check:
        mode = "terminal" if args.terminal else "headless" if args.headless \
               else "options" if args.options else "all"
        sys.exit(0 if check_dependencies(mode) else 1)

    elif args.terminal:
        if not check_dependencies("terminal"):
            sys.exit(1)
        start_terminal(args)

    elif args.headless:
        if not check_dependencies("headless"):
            sys.exit(1)
        start_headless(args)

    elif args.options:
        check_dependencies("options")
        start_options_engine(args)

    elif args.train:
        check_dependencies("train")
        train_model(skip_tcn=False)

    elif args.fast_train:
        check_dependencies("all")
        train_model(skip_tcn=True)

    elif args.backfill:
        backfill_bhavcopy()

    elif args.demo:
        run_demo()

    else:
        p.print_help()
        print("\nQuick start:")
        print("  python run.py --options        # v9 real-time options (simulation)")
        print("  python run.py --terminal       # GPU dashboard")
        print("  python run.py --headless       # API server")
