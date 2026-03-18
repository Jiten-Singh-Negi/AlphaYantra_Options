"""Quick syntax check for all v9 files."""
import ast, pathlib, sys

root = pathlib.Path(__file__).parent
files = [
    "options/chain.py",
    "options/options_engine.py",
    "options/volatility_cnn.py",
    "feed/websocket_feed.py",
    "feed/live_feed.py",
    "monitor/drift_monitor.py",
    "models/ml_engine.py",
    "run.py",
    "test_v9_smoke.py",
    "test_v9_fast.py",
]
errs = []
for rel in files:
    try:
        src = (root / rel).read_text(encoding="utf-8")
        ast.parse(src)
        print("OK  " + rel)
    except FileNotFoundError:
        errs.append(rel + ": file not found")
        print("ERR " + rel + ": file not found")
    except SyntaxError as e:
        errs.append(rel + ": " + str(e))
        print("ERR " + rel + ": " + str(e))

if errs:
    print("\nFAILED (" + str(len(errs)) + "):")
    for e in errs:
        print("  x " + e)
    sys.exit(1)
else:
    print("\nAll " + str(len(files)) + " files syntax OK")
    sys.exit(0)
