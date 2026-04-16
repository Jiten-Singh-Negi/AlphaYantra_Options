"""Smoke test — AlphaYantra v9 new modules"""
import sys
errors = []

# Test 1: websocket_feed.py
try:
    from feed.websocket_feed import (
        BaseOptionsFeed, Bar15MinBuilder, ShoonyaFeed, create_feed, CONTRACT_MULTIPLIERS
    )
    bb = Bar15MinBuilder("NIFTY")
    bb.add_tick(22000.0, 1000)
    bb.add_tick(22010.0, 500)
    feed = create_feed("simulation", symbols=["NIFTY"])
    assert CONTRACT_MULTIPLIERS["NIFTY"] == 25
    assert CONTRACT_MULTIPLIERS["BANKNIFTY"] == 15
    assert CONTRACT_MULTIPLIERS["FINNIFTY"] == 25
    print("OK  feed/websocket_feed.py")
except Exception as e:
    errors.append(f"websocket_feed: {e}")
    print(f"ERR feed/websocket_feed.py: {e}")

# Test 2: volatility_cnn.py
try:
    import numpy as np
    import torch
    from options.volatility_cnn import VolatilityCNN, VolatilityCNNInference, VolatilityCNNTrainer
    model = VolatilityCNN()
    x = torch.randn(2, 1, 4, 5)
    fear, skew = model(x)
    assert fear.shape == (2,), f"fear shape {fear.shape}"
    assert skew.shape == (2,), f"skew shape {skew.shape}"
    assert all(0 <= v <= 1 for v in fear.tolist()), "fear not in [0,1]"

    cnn_inf = VolatilityCNNInference()
    grid = np.random.rand(4, 5).astype("float32")
    res = cnn_inf.predict(grid)
    assert "fear_score" in res and "skew_dir" in res and "regime" in res

    # Quick training test
    trainer = VolatilityCNNTrainer()
    grids   = [np.random.rand(4, 5).astype("float32") for _ in range(20)]
    trainer.fit(grids, epochs=3)
    print("OK  options/volatility_cnn.py")
except Exception as e:
    errors.append(f"volatility_cnn: {e}")
    import traceback; traceback.print_exc()
    print(f"ERR options/volatility_cnn.py: {e}")

# Test 3: ml_engine.py new classes
try:
    import numpy as np
    import pandas as pd
    from models.ml_engine import (
        volatility_adjusted_triple_barrier,
        AttentionTCNModel,
        IsotonicCalibrator,
        MetaLearner,
    )
    df = pd.DataFrame({
        "Close": [100.0 + i for i in range(30)],
        "High":  [101.0 + i for i in range(30)],
        "Low":   [99.0  + i for i in range(30)],
    })
    labels = volatility_adjusted_triple_barrier(df, max_hold=5)
    assert len(labels) == 30
    assert set(labels.unique()).issubset({0, 1, 2}), f"labels: {labels.unique()}"
    print("  triple_barrier OK")

    # AttentionTCNModel forward pass
    model = AttentionTCNModel(n_features=10, n_channels=16, n_levels=2)
    import torch
    x = torch.randn(4, 30, 10)  # batch=4, seq=30, features=10
    dir_probs, iv_delta = model(x)
    assert dir_probs.shape == (4, 4), f"dir_probs shape: {dir_probs.shape}"
    assert iv_delta.shape == (4,), f"iv_delta shape: {iv_delta.shape}"
    assert all(0 <= v <= 1 for v in dir_probs.flatten().tolist()), "dir_probs not in [0,1]"
    print("  AttentionTCNModel OK")

    # IsotonicCalibrator
    cal = IsotonicCalibrator("catboost")
    raw_p = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.6, 0.8, 0.4, 0.95])
    labs  = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0, 1])
    cal.fit(raw_p, labs)
    out = cal.predict(np.array([0.3, 0.7]))
    assert len(out) == 2
    print("  IsotonicCalibrator OK")

    # MetaLearner (unfitted fallback)
    ml = MetaLearner()
    res = ml.predict(0.65, 0.70, 22200.0, 21800.0, 0.35, 0.25, 1)
    assert res["master_direction"] in ("BUY", "SELL", "HOLD"), res
    assert 0 <= res["master_prob"] <= 1
    print("  MetaLearner OK")
    print("OK  models/ml_engine.py (new classes)")
except Exception as e:
    errors.append(f"ml_engine: {e}")
    import traceback; traceback.print_exc()
    print(f"ERR models/ml_engine.py: {e}")

# Test 4: options/options_engine.py
try:
    from options.options_engine import (
        OptionPosition, OptionsPortfolio,
        GreeksRiskController, CVaRSizer, MidPegSniper,
        STATE_PAPER_ONLY, STATE_LIVE, STATE_HALTED,
    )
    # CVaR sizer — positive EV
    sizer = CVaRSizer(portfolio_equity=1_000_000)
    lots  = sizer.size(0.65, 6000, 4000, 150.0, 25)
    assert isinstance(lots, int) and lots >= 0, f"lots={lots}"
    # Negative EV path
    lots0 = sizer.size(0.30, 1000, 8000, 150.0, 25)
    assert lots0 == 0, f"expected 0 lots for -EV, got {lots0}"
    print("  CVaRSizer OK")

    # Portfolio + Greeks controller
    portfolio = OptionsPortfolio()
    pos = OptionPosition(
        "NIFTY", 22000.0, "27-Mar-2025", "CE", 2, 150.0,
        lot_size=25, delta=0.50, gamma=0.001
    )
    portfolio.add_position(pos)
    assert portfolio.n_positions == 1
    assert abs(portfolio.net_delta - 0.50 * 50) < 0.01  # 2 lots × 25

    gc  = GreeksRiskController()
    new_pos = OptionPosition(
        "NIFTY", 22100.0, "27-Mar-2025", "CE", 1, 120.0,
        lot_size=25, delta=0.40, gamma=0.0005
    )
    ok, reason = gc.check(portfolio, new_pos)
    assert isinstance(ok, bool)
    print("  GreeksRiskController OK")

    # MidPegSniper paper fill
    sniper = MidPegSniper(state=STATE_PAPER_ONLY, min_oi=100)
    res = sniper.fire(bid=149.0, ask=151.0, oi=50000, lots=2, lot_size=25,
                      symbol="NIFTY", strike=22000, opt_type="CE")
    assert res["status"] == "PAPER_FILLED", res["status"]
    assert abs(res["price"] - (149.0 + 0.30 * 2.0)) < 0.1

    # Liquidity veto — spread too wide
    res2 = sniper.fire(bid=100.0, ask=110.0, oi=50000, lots=1, lot_size=25)
    assert res2["status"] == "REJECTED", res2["status"]
    print("  MidPegSniper OK")
    print("OK  options/options_engine.py")
except Exception as e:
    errors.append(f"options_engine: {e}")
    import traceback; traceback.print_exc()
    print(f"ERR options/options_engine.py: {e}")

# Test 5: monitor/drift_monitor.py
try:
    import numpy as np
    from monitor.drift_monitor import (
        compute_psi, compute_portfolio_psi,
        ConceptDriftTracker, InfraDriftTracker, DriftMonitor,
    )
    # PSI
    ref = np.random.randn(200)
    cur = np.random.randn(50)
    psi = compute_psi(ref, cur)
    assert isinstance(psi, float) and psi >= 0

    # PSI — identical distributions → ≈0
    psi_same = compute_psi(ref, np.random.randn(100))
    # PSI — shifted distribution → higher
    psi_shift = compute_psi(ref, np.random.randn(100) + 5.0)
    assert psi_shift > psi_same, f"PSI shift {psi_shift} not > same-dist {psi_same}"
    print("  PSI OK")

    # ConceptDriftTracker
    cdt = ConceptDriftTracker(window=20)
    for _ in range(10):
        cdt.record(0.65, 1)
    for _ in range(10):
        cdt.record(0.35, 0)
    report = cdt.compute()
    assert "brier_score" in report and 0 <= report["brier_score"] <= 1
    print("  ConceptDriftTracker OK")

    # InfraDriftTracker
    idt = InfraDriftTracker()
    import time
    for _ in range(5):
        idt.record_tick()
        time.sleep(0.01)
    infra = idt.compute()
    assert "avg_latency_ms" in infra
    print("  InfraDriftTracker OK")
    print("OK  monitor/drift_monitor.py")
except Exception as e:
    errors.append(f"drift_monitor: {e}")
    import traceback; traceback.print_exc()
    print(f"ERR monitor/drift_monitor.py: {e}")

# Test 6: options/chain.py new functions
try:
    import numpy as np
    from options.chain import (
        CONTRACT_MULTIPLIERS, gex_signal, grid_to_features,
        HeavyweightDivergence, _DELTA_TARGETS, _DTE_BRACKETS,
    )
    assert len(_DELTA_TARGETS) == 5
    assert len(_DTE_BRACKETS) == 4
    assert CONTRACT_MULTIPLIERS["NIFTY"] == 25
    assert gex_signal(2e9)  == "STRONG_PIN"
    assert gex_signal(0.5e9) == "PIN"
    assert gex_signal(-0.5e9) == "VOL_EXPANSION"
    assert gex_signal(-2e9)  == "CRASH_RISK"

    # grid_to_features
    grid = np.zeros((4, 5), dtype="float32")
    grid[0, 1] = 0.40   # 25D put IV
    grid[0, 3] = 0.20   # 25D call IV
    grid[3, 2] = 0.35   # back-month ATM
    grid[0, 2] = 0.25   # front ATM
    feats = grid_to_features(grid)
    assert feats["vol_grid_skew_25d"] > 0, "put skew should be positive"
    assert feats["vol_grid_term_slope"] > 0, "normal curve should be positive"

    # HeavyweightDivergence
    hwd = HeavyweightDivergence()
    hwd.update_quote("RELIANCE", 2950.0)
    hwd.update_quote("RELIANCE", 2960.0)
    hwd.update_quote("HDFCBANK", 1720.0)
    hwd.update_quote("HDFCBANK", 1725.0)
    hwd.update_quote("ICICIBANK", 1280.0)
    hwd.update_quote("ICICIBANK", 1285.0)
    res = hwd.check("BUY")
    assert "veto" in res and isinstance(res["veto"], bool)
    assert res["veto"] == False, "all heavyweights up → should confirm BUY, no veto"
    print("OK  options/chain.py (GEX / vol-grid / HeavyweightDivergence)")
except Exception as e:
    errors.append(f"chain: {e}")
    import traceback; traceback.print_exc()
    print(f"ERR options/chain.py: {e}")

# Test 7: telemetry/bridge.py + get_live_state()
try:
    from telemetry.bridge import TelemetryBridge
    from options.options_engine import ExecutionEngine

    # Test TelemetryBridge with no engine (mock mode)
    bridge = TelemetryBridge()
    snap = bridge._collect_snapshot()
    assert snap["type"] == "telemetry"
    assert "engine" in snap
    assert "risk" in snap
    assert "drift" in snap
    assert snap["engine"]["engine_state"] == "PAPER_ONLY"  # mock fallback
    print("  TelemetryBridge (mock) OK")

    # Test get_live_state on ExecutionEngine
    eng = ExecutionEngine(portfolio_equity=500_000, symbol="NIFTY")
    state = eng.get_live_state()
    assert state["engine_state"] == "PAPER_ONLY"
    assert state["symbol"] == "NIFTY"
    assert "portfolio" in state
    assert "greeks_limits" in state
    assert "sniper" in state
    assert "cvar" in state
    assert state["portfolio"]["n_positions"] == 0
    assert state["greeks_limits"]["max_net_delta"] == 50.0
    assert state["sniper"]["peg_ratio"] == 0.30
    assert state["cvar"]["portfolio_equity"] == 500_000
    print("  get_live_state() OK")

    # Test bridge with real engine
    bridge2 = TelemetryBridge(engine=eng)
    snap2 = bridge2._collect_snapshot()
    assert snap2["engine"]["engine_state"] == "PAPER_ONLY"
    assert snap2["engine"]["symbol"] == "NIFTY"
    print("  TelemetryBridge (with engine) OK")

    # Test bridge stats
    stats = bridge2.get_stats()
    assert stats["running"] == False  # not started
    assert stats["snapshot_hz"] == 10
    print("  Bridge stats OK")

    print("OK  telemetry/bridge.py + get_live_state()")
except Exception as e:
    errors.append(f"telemetry: {e}")
    import traceback; traceback.print_exc()
    print(f"ERR telemetry/bridge.py: {e}")

# Summary
print()
if errors:
    print(f"SMOKE TEST FAILURES ({len(errors)}):")
    for e in errors:
        print(f"  x {e}")
    sys.exit(1)
else:
    print("All 7 v9 module smoke tests PASSED")
    sys.exit(0)
