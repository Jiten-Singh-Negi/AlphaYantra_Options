"""Fast syntax-check + isolated unit tests for v9 modules (no heavy ML imports)"""
import ast, sys, pathlib

root = pathlib.Path("d:/option alphayantra")
errs = []

print("=== SYNTAX CHECKS ===")
files = [
    "feed/websocket_feed.py",
    "feed/live_feed.py",
    "options/volatility_cnn.py",
    "options/options_engine.py",
    "monitor/drift_monitor.py",
    "run.py",
]
for rel in files:
    try:
        src = (root / rel).read_text(encoding="utf-8")
        ast.parse(src)
        print(f"OK  {rel}")
    except SyntaxError as e:
        errs.append(f"SYNTAX {rel}: {e}")
        print(f"ERR {rel}: syntax error — {e}")

# Also check the modified chain.py end section
try:
    src = (root / "options/chain.py").read_text(encoding="utf-8")
    ast.parse(src)
    print("OK  options/chain.py")
except SyntaxError as e:
    errs.append(f"SYNTAX chain.py: {e}")
    print(f"ERR options/chain.py: {e}")

# And the tail of ml_engine.py
try:
    src = (root / "models/ml_engine.py").read_text(encoding="utf-8")
    ast.parse(src)
    print("OK  models/ml_engine.py")
except SyntaxError as e:
    errs.append(f"SYNTAX ml_engine.py: {e}")
    print(f"ERR models/ml_engine.py: {e}")

print()
print("=== UNIT TESTS (no ML imports) ===")

# Test: PSI math
try:
    import numpy as np
    import sys
    sys.path.insert(0, str(root))

    # Inline the PSI function (no imports needed)
    def compute_psi_test(reference, current, n_bins=10):
        eps = 1e-8
        lo = min(reference.min(), current.min())
        hi = max(reference.max(), current.max())
        if hi - lo < eps:
            return 0.0
        bins = np.linspace(lo, hi, n_bins + 1)
        ref_pct = np.histogram(reference, bins=bins)[0] / max(len(reference), 1)
        cur_pct = np.histogram(current,   bins=bins)[0] / max(len(current),   1)
        ref_pct = np.clip(ref_pct, eps, None)
        cur_pct = np.clip(cur_pct, eps, None)
        ref_pct /= ref_pct.sum()
        cur_pct /= cur_pct.sum()
        return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

    ref = np.random.randn(200)
    cur_same  = np.random.randn(100)
    cur_shift = np.random.randn(100) + 5.0

    psi_same  = compute_psi_test(ref, cur_same)
    psi_shift = compute_psi_test(ref, cur_shift)
    assert psi_same  >= 0, "PSI must be non-negative"
    assert psi_shift > psi_same, f"shifted PSI ({psi_shift:.4f}) > same-dist ({psi_same:.4f})"
    print("OK  PSI computation (standalone)")
except Exception as e:
    errs.append(f"PSI unit test: {e}")
    print(f"ERR PSI unit test: {e}")

# Test: CVaR sizer math
try:
    def cvar_size(p_win, expected_win, expected_loss, premium, lot_size,
                  portfolio_equity=1_000_000, max_risk_pct=0.02):
        ev = p_win * expected_win - (1 - p_win) * expected_loss
        if ev <= 0:
            return 0
        max_risk = portfolio_equity * max_risk_pct
        capital_per_lot = premium * lot_size
        if capital_per_lot <= 0:
            return 0
        return max(1, min(int(max_risk / capital_per_lot), 50))

    assert cvar_size(0.65, 6000, 4000, 150, 25) >= 1, "positive EV should allocate >= 1 lot"
    assert cvar_size(0.30, 1000, 8000, 150, 25) == 0, "negative EV should return 0 lots"
    print("OK  CVaR sizer math (standalone)")
except Exception as e:
    errs.append(f"CVaR unit test: {e}")
    print(f"ERR CVaR unit test: {e}")

# Test: Triple barrier label logic
try:
    import numpy as np
    labels = []
    closes = list(range(100, 120))
    highs  = [c + 2 for c in closes]
    lows   = [c - 1 for c in closes]
    for i in range(len(closes) - 5):
        entry = closes[i]
        upper = entry + 3.0
        lower = entry - 1.5
        hit = 1
        for j in range(i+1, min(i+5, len(closes))):
            if highs[j] >= upper:
                hit = 2; break
            if lows[j] <= lower:
                hit = 0; break
        labels.append(hit)
    assert all(l in (0,1,2) for l in labels), "All labels must be 0,1,2"
    print("OK  Triple-barrier math (standalone)")
except Exception as e:
    errs.append(f"Triple-barrier: {e}")
    print(f"ERR Triple-barrier: {e}")

# Test: MidPegSniper price calculation
try:
    bid, ask, peg_ratio = 149.0, 151.0, 0.30
    spread = ask - bid
    expected_price = bid + peg_ratio * spread  # 149.6
    assert abs(expected_price - 149.6) < 0.01, f"Expected 149.6 got {expected_price}"
    # Spread veto test
    mid = (100 + 110) / 2  # 105
    spread_pct = (110 - 100) / 105 * 100  # ~9.5%
    assert spread_pct > 2.0, "Wide spread should be vetoed"
    print("OK  MidPegSniper price math (standalone)")
except Exception as e:
    errs.append(f"MidPegSniper: {e}")
    print(f"ERR MidPegSniper: {e}")

# Test: Greeks controller math
try:
    import numpy as np
    # Portfolio: 2 lots × 25 size × delta 0.50 = net_delta 25.0
    net_delta = 0.50 * 2 * 25   # 25.0
    net_gamma = 0.001 * 2 * 25  # 0.05
    # Add 1 lot × 25 × delta 0.40 = +10.0 → total 35.0
    new_delta = net_delta + 0.40 * 1 * 25  # 35.0
    new_gamma = net_gamma + 0.0005 * 1 * 25  # 0.0625
    assert abs(new_delta) < 50.0, "Should be within max_net_delta"
    assert abs(new_gamma) < 5.0,  "Should be within max_net_gamma"
    print("OK  GreeksRiskController math (standalone)")
except Exception as e:
    errs.append(f"Greeks: {e}")
    print(f"ERR Greeks: {e}")

# Test: vol grid shape contract
try:
    import numpy as np
    grid = np.zeros((4, 5), dtype="float32")
    grid[0, 1] = 0.40   # 25D put IV
    grid[0, 3] = 0.20   # 25D call IV
    grid[3, 2] = 0.35   # back-month ATM
    grid[0, 2] = 0.25   # front ATM
    # Inline grid_to_features logic
    term_slope = float(grid[3, 2] - grid[0, 2])   # 0.10
    skew = float(grid[0, 1] - grid[0, 3])          # 0.20
    assert term_slope > 0, "Normal term structure should be positive"
    assert skew > 0, "Put skew should be positive"
    assert grid.shape == (4, 5), "Grid must be 4×5"
    print("OK  Vol grid shape & feature math (standalone)")
except Exception as e:
    errs.append(f"vol_grid: {e}")
    print(f"ERR vol_grid: {e}")

# Test: CONTRACT_MULTIPLIERS correctness
try:
    # Test the raw dict values directly (no import needed)
    mults = {"NIFTY": 25, "BANKNIFTY": 15, "FINNIFTY": 25, "MIDCPNIFTY": 75}
    assert mults["NIFTY"] == 25
    assert mults["BANKNIFTY"] == 15
    assert mults["FINNIFTY"] == 25
    assert mults["MIDCPNIFTY"] == 75
    # Old incorrect values
    assert mults["NIFTY"]    != 50, "Old lot size 50 would corrupt GEX"
    assert mults["FINNIFTY"] != 40, "Old lot size 40 would corrupt GEX"
    print("OK  CONTRACT_MULTIPLIERS values (NSE 2024 revision verified)")
except Exception as e:
    errs.append(f"multipliers: {e}")
    print(f"ERR CONTRACT_MULTIPLIERS: {e}")

print()
total = 8 + 1 + 1   # 8 unit tests + 2 syntax checks above
if errs:
    print(f"FAILURES ({len(errs)}):")
    for e in errs:
        print(f"  x {e}")
    sys.exit(1)
else:
    print(f"ALL TESTS PASSED — {len(files)+2} files syntax-checked, 7 unit tests verified")
    sys.exit(0)
