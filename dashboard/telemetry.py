"""
dashboard/telemetry.py
──────────────────────
Command Center — Real-time engine telemetry dashboard.
Served at GET /command-center

4-quadrant layout:
  Q1 (top-left):     Volatility Heatmap — CNN fear gauge + IV grid
  Q2 (top-right):    Execution Sniper   — MidPeg target + fill stats
  Q3 (bottom-left):  Risk Governance    — ΣΔ/ΣΓ/ΣVega gauges + circuit breaker
  Q4 (bottom-right): Portfolio & Positions — live Greeks per position
"""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

COMMAND_CENTER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AlphaYantra — Command Center</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<style>
  /* ═══════════════════════════════════════════════════════════════════════
     DESIGN SYSTEM — Dark mode, glassmorphism, premium feel
     ═══════════════════════════════════════════════════════════════════════ */
  :root {
    --bg:       #06080d;
    --surface:  #0d1117;
    --card:     #13171f;
    --border:   #1e2530;
    --border-l: #2a3140;
    --text:     #e6edf3;
    --muted:    #7d8590;
    --accent:   #58a6ff;
    --accent-d: #1f6feb;
    --green:    #3fb950;
    --green-d:  #238636;
    --red:      #f85149;
    --red-d:    #da3633;
    --yellow:   #d29922;
    --orange:   #ffa657;
    --purple:   #bc8cff;
    --cyan:     #39d4e0;
    --glass:    rgba(13,17,23,0.75);
    --glow-g:   0 0 20px rgba(63,185,80,0.15);
    --glow-r:   0 0 20px rgba(248,81,73,0.15);
    --glow-a:   0 0 20px rgba(88,166,255,0.15);
    --radius:   10px;
    --font:     'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --mono:     'JetBrains Mono', 'Cascadia Code', 'Fira Code', monospace;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font);
    font-size: 13px;
    line-height: 1.5;
    overflow: hidden;
    height: 100vh;
  }

  /* ── Top Bar ── */
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 20px;
    background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(20px);
    position: relative; z-index: 100;
  }
  .logo {
    display: flex; align-items: center; gap: 10px;
    font-size: 16px; font-weight: 800;
    background: linear-gradient(135deg, var(--accent), var(--cyan));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    letter-spacing: 1.5px;
  }
  .logo-icon { font-size: 20px; -webkit-text-fill-color: initial; }
  .topbar-right { display: flex; align-items: center; gap: 16px; }
  .ws-status {
    display: flex; align-items: center; gap: 6px;
    font-size: 11px; color: var(--muted); font-weight: 500;
  }
  .ws-dot {
    width: 8px; height: 8px; border-radius: 50%;
    transition: all 0.3s;
  }
  .ws-dot.connected { background: var(--green); box-shadow: var(--glow-g); animation: pulse 2s infinite; }
  .ws-dot.disconnected { background: var(--red); box-shadow: var(--glow-r); }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
  .engine-badge {
    padding: 3px 10px; border-radius: 20px;
    font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
    text-transform: uppercase;
  }
  .badge-paper { background: rgba(88,166,255,0.12); color: var(--accent); border: 1px solid rgba(88,166,255,0.25); }
  .badge-live  { background: rgba(63,185,80,0.12);  color: var(--green);  border: 1px solid rgba(63,185,80,0.25); }
  .badge-halt  { background: rgba(248,81,73,0.12);  color: var(--red);    border: 1px solid rgba(248,81,73,0.25); }
  .clock { font-family: var(--mono); font-size: 12px; color: var(--muted); font-weight: 500; }
  .fps-counter { font-family: var(--mono); font-size: 10px; color: var(--muted); opacity: 0.5; }

  /* ── 4-Quadrant Grid ── */
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 1px;
    height: calc(100vh - 46px);
    background: var(--border);
  }

  /* ── Card (quadrant) ── */
  .quad {
    background: var(--surface);
    padding: 16px;
    overflow-y: auto;
    display: flex; flex-direction: column;
  }
  .quad-header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 12px; flex-shrink: 0;
  }
  .quad-title {
    font-size: 11px; font-weight: 700; letter-spacing: 1px;
    text-transform: uppercase; color: var(--muted);
    display: flex; align-items: center; gap: 8px;
  }
  .quad-title .icon { font-size: 14px; }
  .quad-badge {
    font-size: 10px; padding: 2px 8px; border-radius: 12px;
    background: var(--card); border: 1px solid var(--border);
    color: var(--muted); font-weight: 600;
  }

  /* ── Metric Cards ── */
  .metric-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 8px; margin-bottom: 12px;
  }
  .metric {
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; transition: border-color 0.3s;
  }
  .metric:hover { border-color: var(--border-l); }
  .metric-label { font-size: 10px; color: var(--muted); font-weight: 600; letter-spacing: 0.5px; margin-bottom: 4px; }
  .metric-value {
    font-size: 20px; font-weight: 700; font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
  }
  .metric-sub { font-size: 10px; color: var(--muted); margin-top: 2px; }

  /* ── Gauge Bars ── */
  .gauge { margin-bottom: 10px; }
  .gauge-header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 4px;
  }
  .gauge-label { font-size: 11px; font-weight: 600; color: var(--text); }
  .gauge-value { font-size: 11px; font-family: var(--mono); font-weight: 600; }
  .gauge-track {
    height: 6px; background: #1c2128; border-radius: 3px;
    overflow: hidden; position: relative;
  }
  .gauge-fill {
    height: 100%; border-radius: 3px;
    transition: width 0.4s ease, background 0.4s;
    position: relative;
  }
  .gauge-fill::after {
    content: ''; position: absolute; right: 0; top: -1px;
    width: 2px; height: 8px; background: white; border-radius: 1px;
    opacity: 0.6;
  }

  /* ── IV Heatmap Grid ── */
  .iv-grid {
    display: grid; grid-template-columns: repeat(5, 1fr);
    gap: 3px; margin: 8px 0;
  }
  .iv-cell {
    aspect-ratio: 1.4;
    border-radius: 4px;
    display: flex; align-items: center; justify-content: center;
    font-family: var(--mono); font-size: 10px; font-weight: 600;
    transition: all 0.3s;
    border: 1px solid transparent;
  }
  .iv-cell:hover { transform: scale(1.08); border-color: var(--accent); z-index: 1; }
  .iv-labels {
    display: grid; grid-template-columns: repeat(5, 1fr);
    gap: 3px; margin-bottom: 2px;
  }
  .iv-labels span {
    font-size: 9px; color: var(--muted); text-align: center;
    font-weight: 600; letter-spacing: 0.3px;
  }
  .iv-row-labels {
    display: flex; flex-direction: column; gap: 3px;
    margin-right: 6px; justify-content: space-around;
  }
  .iv-row-labels span {
    font-size: 9px; color: var(--muted); font-weight: 600;
    text-align: right; line-height: 1;
  }

  /* ── Fear Gauge (arc) ── */
  .fear-gauge-wrap {
    display: flex; flex-direction: column; align-items: center;
    padding: 8px 0;
  }
  .fear-arc {
    width: 120px; height: 65px; position: relative; overflow: hidden;
  }
  .fear-arc svg { width: 120px; height: 65px; }
  .fear-label {
    font-size: 22px; font-weight: 800; font-family: var(--mono);
    margin-top: -8px;
  }
  .fear-regime {
    font-size: 10px; font-weight: 700; letter-spacing: 1px;
    text-transform: uppercase; margin-top: 2px;
    padding: 2px 10px; border-radius: 10px;
  }

  /* ── Sniper Reticle ── */
  .sniper-vis {
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 14px; margin: 8px 0;
  }
  .spread-bar {
    position: relative; height: 32px;
    background: linear-gradient(90deg, rgba(63,185,80,0.08), rgba(248,81,73,0.08));
    border-radius: 6px; margin: 8px 0;
    border: 1px solid var(--border);
  }
  .spread-label-left, .spread-label-right {
    position: absolute; top: 50%; transform: translateY(-50%);
    font-size: 10px; font-family: var(--mono); font-weight: 600;
    padding: 0 8px;
  }
  .spread-label-left { left: 0; color: var(--green); }
  .spread-label-right { right: 0; color: var(--red); }
  .peg-marker {
    position: absolute; top: 2px; bottom: 2px;
    width: 3px; border-radius: 2px;
    background: var(--accent); box-shadow: var(--glow-a);
    transition: left 0.3s;
  }
  .peg-marker::after {
    content: '▼'; position: absolute; top: -14px; left: 50%;
    transform: translateX(-50%); font-size: 8px; color: var(--accent);
  }

  /* ── Positions Table ── */
  .pos-table {
    width: 100%; border-collapse: collapse;
    font-size: 11px; font-family: var(--mono);
  }
  .pos-table th {
    font-size: 10px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.5px;
    padding: 6px 8px; border-bottom: 1px solid var(--border);
    text-align: left;
  }
  .pos-table td {
    padding: 6px 8px; border-bottom: 1px solid #1c2128;
    font-variant-numeric: tabular-nums;
  }
  .pos-table tr:hover td { background: var(--card); }

  /* ── Circuit Breaker Pill ── */
  .circuit-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 20px;
    font-size: 11px; font-weight: 700; letter-spacing: 0.5px;
  }
  .circuit-ok   { background: rgba(63,185,80,0.1);  color: var(--green);  border: 1px solid rgba(63,185,80,0.2); }
  .circuit-trip { background: rgba(248,81,73,0.1);   color: var(--red);    border: 1px solid rgba(248,81,73,0.2); }

  /* ── Kill Switch Button ── */
  .kill-btn {
    width: 100%; padding: 8px 16px; border-radius: 8px;
    cursor: pointer; font-size: 12px; font-weight: 700;
    letter-spacing: 0.5px; transition: all 0.2s;
    border: 1px solid;
  }
  .kill-off {
    background: rgba(63,185,80,0.08); color: var(--green);
    border-color: rgba(63,185,80,0.2);
  }
  .kill-off:hover { background: rgba(63,185,80,0.15); }
  .kill-on {
    background: rgba(248,81,73,0.08); color: var(--red);
    border-color: rgba(248,81,73,0.2);
  }
  .kill-on:hover { background: rgba(248,81,73,0.15); }

  /* ── Empty state ── */
  .empty-state {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 32px; color: var(--muted); gap: 8px;
    flex: 1;
  }
  .empty-state .icon { font-size: 28px; opacity: 0.4; }
  .empty-state .msg  { font-size: 12px; text-align: center; }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

  /* ── Separator ── */
  .sep { height: 1px; background: var(--border); margin: 12px 0; }

  /* ── Micro-animations ── */
  .flash { animation: flash-val 0.3s ease; }
  @keyframes flash-val { 0%{background:rgba(88,166,255,0.15)} 100%{background:transparent} }
</style>
</head>
<body>

<!-- ═══════════════════ TOP BAR ═══════════════════ -->
<div class="topbar">
  <div class="logo">
    <span class="logo-icon">⚡</span>
    <span>ALPHAYANTRA</span>
    <span style="font-size:10px;font-weight:500;opacity:0.5;letter-spacing:0.5px;-webkit-text-fill-color:var(--muted)">COMMAND CENTER</span>
  </div>
  <div class="topbar-right">
    <span class="engine-badge badge-paper" id="engineBadge">PAPER</span>
    <div class="ws-status">
      <span class="ws-dot disconnected" id="wsDot"></span>
      <span id="wsLabel">Connecting...</span>
    </div>
    <span class="clock" id="clock">--:--:-- IST</span>
    <span class="fps-counter" id="fps">0 fps</span>
  </div>
</div>

<div id="renderErrorBanner" style="display:none; background:var(--red); color:white; padding:8px 16px; font-size:12px; font-weight:600; text-align:center;"></div>

<!-- ═══════════════════ 4-QUADRANT GRID ═══════════════════ -->
<div class="grid">

  <!-- ── Q1: VOLATILITY HEATMAP ── -->
  <div class="quad" id="q1">
    <div class="quad-header">
      <div class="quad-title"><span class="icon">🌡️</span> Volatility Surface</div>
      <span class="quad-badge" id="volRegime">NORMAL</span>
    </div>

    <div style="display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap">
      <!-- Fear Gauge -->
      <div class="fear-gauge-wrap">
        <div class="fear-arc">
          <svg viewBox="0 0 120 65">
            <path d="M 10 60 A 50 50 0 0 1 110 60" fill="none" stroke="#1c2128" stroke-width="8" stroke-linecap="round"/>
            <path d="M 10 60 A 50 50 0 0 1 110 60" fill="none" stroke="url(#fearGrad)" stroke-width="8" stroke-linecap="round"
                  id="fearArc" stroke-dasharray="0 157" style="transition: stroke-dasharray 0.5s"/>
            <defs>
              <linearGradient id="fearGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stop-color="#3fb950"/>
                <stop offset="50%" stop-color="#d29922"/>
                <stop offset="100%" stop-color="#f85149"/>
              </linearGradient>
            </defs>
          </svg>
        </div>
        <div class="fear-label" id="fearScore">0.00</div>
        <div class="fear-regime" id="fearRegime" style="background:rgba(63,185,80,0.1);color:var(--green)">CALM</div>
        <div style="font-size:10px;color:var(--muted);margin-top:4px">CNN Fear Score</div>
      </div>

      <!-- Skew Indicator -->
      <div style="flex:1;min-width:140px">
        <div class="metric-row" style="grid-template-columns:1fr 1fr">
          <div class="metric">
            <div class="metric-label">Skew Direction</div>
            <div class="metric-value" id="skewDir" style="font-size:16px">0.00</div>
            <div class="metric-sub" id="skewLabel">Neutral</div>
          </div>
          <div class="metric">
            <div class="metric-label">Vol Regime</div>
            <div class="metric-value" id="volRegimeVal" style="font-size:14px;color:var(--green)">CALM</div>
            <div class="metric-sub">CNN classification</div>
          </div>
        </div>
      </div>
    </div>

    <!-- IV Surface Grid -->
    <div style="margin-top:8px">
      <div style="font-size:10px;color:var(--muted);margin-bottom:6px;font-weight:600">IMPLIED VOLATILITY SURFACE (4×5) <span id="ivStatus" style="color:var(--yellow);font-weight:400">— awaiting live data</span></div>
      <div style="display:flex">
        <div class="iv-row-labels" id="ivRowLabels">
          <span>0DTE</span><span>7DTE</span><span>14DTE</span><span>30DTE</span>
        </div>
        <div style="flex:1">
          <div class="iv-labels">
            <span>10Δp</span><span>25Δp</span><span>ATM</span><span>25Δc</span><span>10Δc</span>
          </div>
          <div class="iv-grid" id="ivGrid"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- ── Q2: EXECUTION SNIPER ── -->
  <div class="quad" id="q2">
    <div class="quad-header">
      <div class="quad-title"><span class="icon">🎯</span> Execution Sniper</div>
      <span class="quad-badge" id="sniperState">PAPER</span>
    </div>

    <!-- Sniper Stats -->
    <div class="metric-row" style="grid-template-columns:repeat(4,1fr)">
      <div class="metric">
        <div class="metric-label">Orders Placed</div>
        <div class="metric-value" id="ordPlaced">0</div>
      </div>
      <div class="metric">
        <div class="metric-label">Filled</div>
        <div class="metric-value" id="ordFilled" style="color:var(--green)">0</div>
      </div>
      <div class="metric">
        <div class="metric-label">Paper</div>
        <div class="metric-value" id="ordPaper" style="color:var(--accent)">0</div>
      </div>
      <div class="metric">
        <div class="metric-label">Fill Rate</div>
        <div class="metric-value" id="fillRate">0%</div>
      </div>
    </div>

    <!-- Spread Visualiser -->
    <div class="sniper-vis">
      <div style="display:flex;justify-content:space-between;margin-bottom:4px">
        <span style="font-size:10px;color:var(--muted);font-weight:600">BID / ASK SPREAD</span>
        <span style="font-size:10px;font-family:var(--mono);color:var(--accent)" id="pegPct">30%</span>
      </div>
      <div class="spread-bar">
        <span class="spread-label-left" id="bidLabel">₹0</span>
        <span class="spread-label-right" id="askLabel">₹0</span>
        <div class="peg-marker" id="pegMarker" style="left:30%"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:9px;color:var(--muted)">
        <span>BID</span>
        <span>Mid-Peg Target</span>
        <span>ASK</span>
      </div>
    </div>

    <!-- Sniper Config -->
    <div class="metric-row" style="grid-template-columns:repeat(3,1fr)">
      <div class="metric">
        <div class="metric-label">Peg Ratio</div>
        <div class="metric-value" id="pegRatio" style="font-size:16px">0.30</div>
      </div>
      <div class="metric">
        <div class="metric-label">Max Spread %</div>
        <div class="metric-value" id="maxSpread" style="font-size:16px">2.0%</div>
      </div>
      <div class="metric">
        <div class="metric-label">Min OI</div>
        <div class="metric-value" id="minOI" style="font-size:16px">500</div>
      </div>
    </div>

    <!-- CVaR Info -->
    <div class="sep"></div>
    <div style="font-size:10px;color:var(--muted);font-weight:600;margin-bottom:8px">POSITION SIZING (CVaR)</div>
    <div class="metric-row" style="grid-template-columns:1fr 1fr">
      <div class="metric">
        <div class="metric-label">Portfolio Equity</div>
        <div class="metric-value" id="cvarEquity" style="font-size:16px">₹10,00,000</div>
      </div>
      <div class="metric">
        <div class="metric-label">Max Risk / Trade</div>
        <div class="metric-value" id="cvarRisk" style="font-size:16px">2.0%</div>
      </div>
    </div>
  </div>

  <!-- ── Q3: RISK GOVERNANCE ── -->
  <div class="quad" id="q3">
    <div class="quad-header">
      <div class="quad-title"><span class="icon">🛡️</span> Risk Governance</div>
      <span class="circuit-pill circuit-ok" id="circuitPill">
        <span>●</span> Circuit OK
      </span>
    </div>

    <!-- Greeks Gauges -->
    <div class="gauge">
      <div class="gauge-header">
        <span class="gauge-label">|Σ Delta|</span>
        <span class="gauge-value" id="deltaVal">0.00 / 50.0</span>
      </div>
      <div class="gauge-track">
        <div class="gauge-fill" id="deltaGauge" style="width:0%;background:var(--green)"></div>
      </div>
    </div>
    <div class="gauge">
      <div class="gauge-header">
        <span class="gauge-label">|Σ Gamma|</span>
        <span class="gauge-value" id="gammaVal">0.00000 / 5.0</span>
      </div>
      <div class="gauge-track">
        <div class="gauge-fill" id="gammaGauge" style="width:0%;background:var(--green)"></div>
      </div>
    </div>
    <div class="gauge">
      <div class="gauge-header">
        <span class="gauge-label">|Σ Vega|</span>
        <span class="gauge-value" id="vegaVal">0.00 / 200.0</span>
      </div>
      <div class="gauge-track">
        <div class="gauge-fill" id="vegaGauge" style="width:0%;background:var(--green)"></div>
      </div>
    </div>

    <div class="sep"></div>

    <!-- Risk Manager Status -->
    <div style="font-size:10px;color:var(--muted);font-weight:600;margin-bottom:8px">RISK MANAGER</div>
    <div class="metric-row" style="grid-template-columns:repeat(3,1fr)">
      <div class="metric">
        <div class="metric-label">Daily P&L</div>
        <div class="metric-value" id="riskPnl" style="font-size:16px;color:var(--green)">₹0</div>
      </div>
      <div class="metric">
        <div class="metric-label">Drawdown</div>
        <div class="metric-value" id="riskDD" style="font-size:16px">0.0%</div>
      </div>
      <div class="metric">
        <div class="metric-label">Trades Today</div>
        <div class="metric-value" id="riskTrades" style="font-size:16px">0</div>
      </div>
    </div>

    <div class="metric-row" style="grid-template-columns:1fr 1fr">
      <div class="metric">
        <div class="metric-label">Capital Deployed</div>
        <div class="metric-value" id="riskDeployed" style="font-size:16px">0%</div>
      </div>
      <div class="metric">
        <div class="metric-label">Open Positions</div>
        <div class="metric-value" id="riskPos" style="font-size:16px">0 / 10</div>
      </div>
    </div>

    <!-- Kill Switch -->
    <button class="kill-btn kill-off" id="killBtn" onclick="toggleKill()">
      🟢 Trading Active — Click to Emergency Stop
    </button>
  </div>

  <!-- ── Q4: PORTFOLIO & POSITIONS ── -->
  <div class="quad" id="q4">
    <div class="quad-header">
      <div class="quad-title"><span class="icon">📋</span> Portfolio & Positions</div>
      <span class="quad-badge" id="posCount">0 positions</span>
    </div>

    <!-- Portfolio Summary -->
    <div class="metric-row" style="grid-template-columns:repeat(4,1fr)">
      <div class="metric">
        <div class="metric-label">Σ Delta</div>
        <div class="metric-value" id="portDelta" style="font-size:16px">0.00</div>
      </div>
      <div class="metric">
        <div class="metric-label">Σ Gamma</div>
        <div class="metric-value" id="portGamma" style="font-size:16px">0.000</div>
      </div>
      <div class="metric">
        <div class="metric-label">Σ Theta</div>
        <div class="metric-value" id="portTheta" style="font-size:16px">0.00</div>
      </div>
      <div class="metric">
        <div class="metric-label">Total P&L</div>
        <div class="metric-value" id="portPnl" style="font-size:16px;color:var(--green)">₹0</div>
      </div>
    </div>

    <div class="sep"></div>

    <!-- Positions Table -->
    <div style="overflow-x:auto;flex:1" id="posTableWrap">
      <div class="empty-state" id="posEmpty">
        <span class="icon">📭</span>
        <span class="msg">No open positions<br>Trades will appear here in real-time</span>
      </div>
      <table class="pos-table" id="posTable" style="display:none">
        <thead>
          <tr>
            <th>Type</th><th>Strike</th><th>Expiry</th><th>Lots</th>
            <th>Entry</th><th>LTP</th><th>Δ</th><th>γ</th><th>P&L</th>
          </tr>
        </thead>
        <tbody id="posBody"></tbody>
      </table>
    </div>
  </div>

</div>

<!-- ═══════════════════ JAVASCRIPT ENGINE ═══════════════════ -->
<script>
// ── State & Config ──
const _host  = window.location.hostname || 'localhost';
const _proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
const WS_URL = `${_proto}://${_host}:${window.location.port || 8000}/ws/telemetry`;
const API    = `${window.location.protocol}//${_host}:${window.location.port || 8000}`;

let _prev = {};          // previous state for dirty-check
let _frameCount = 0;
let _lastFpsTime = performance.now();
let _wsReconnectDelay = 1000;
const MAX_FPS = 10;
const FRAME_INTERVAL = 1000 / MAX_FPS;
let _lastFrameTime = 0;
let _pendingData = null;
const _errBannerEl = document.getElementById('renderErrorBanner');

// ── Clock ──
function updateClock() {
  const now = new Date();
  const ist = new Date(now.toLocaleString('en-US', {timeZone:'Asia/Kolkata'}));
  document.getElementById('clock').textContent =
    ist.toLocaleTimeString('en-IN', {hour:'2-digit',minute:'2-digit',second:'2-digit'}) + ' IST';
}
setInterval(updateClock, 1000); updateClock();

// ── FPS Counter ──
function updateFps() {
  const now = performance.now();
  const dt = now - _lastFpsTime;
  if (dt >= 1000) {
    document.getElementById('fps').textContent = Math.round(_frameCount * 1000 / dt) + ' fps';
    _frameCount = 0;
    _lastFpsTime = now;
  }
}

// ── Helpers ──
const fmt = n => '₹' + (+n).toLocaleString('en-IN', {minimumFractionDigits:0, maximumFractionDigits:0});
const fmtD = (n,d=2) => (+n).toFixed(d);
const pct = (v,max) => Math.min(100, Math.max(0, Math.abs(v) / Math.max(max,0.001) * 100));
let _lastSafeNumWarn = 0;
let _safeNumCorruptCount = 0;
const safeNum = (v) => {
  if (typeof v === 'number' && isFinite(v)) return v;
  _safeNumCorruptCount++;
  const now = performance.now();
  if (now - _lastSafeNumWarn > 1000) {
    console.warn(`safeNum: ${_safeNumCorruptCount} corrupt value(s) detected (latest: ${v})`);
    _lastSafeNumWarn = now;
    _safeNumCorruptCount = 0;
  }
  return null;  // DO NOT return 0 — that masks data corruption
};

function gaugeColor(pctVal) {
  if (pctVal < 50) return 'var(--green)';
  if (pctVal < 80) return 'var(--yellow)';
  return 'var(--red)';
}

function ivColor(val) {
  // val 0-1 normalised IV → green(low) → yellow → red(high)
  const v = Math.max(0, Math.min(1, val));
  if (v < 0.3) return `rgba(63,185,80,${0.15 + v})`;
  if (v < 0.6) return `rgba(210,153,34,${0.15 + v * 0.5})`;
  return `rgba(248,81,73,${0.15 + v * 0.6})`;
}

// ── Dirty-check DOM updater ──
function setIfChanged(id, value, styleKey, styleVal) {
  const key = id + (styleKey || '');
  if (_prev[key] === value) return;
  _prev[key] = value;
  const el = document.getElementById(id);
  if (!el) return;
  if (styleKey) {
    el.style[styleKey] = styleVal;
  } else {
    el.textContent = value;
  }
}

// ── Render Frame (capped at MAX_FPS) ──
function renderFrame(data) {
  const now = performance.now();
  if (now - _lastFrameTime < FRAME_INTERVAL) {
    _pendingData = data;
    return;
  }
  _lastFrameTime = now;
  _pendingData = null;
  _frameCount++;
  updateFps();

  if (!data || data.type === 'ping') return;

  try { // Wrap entire render in try-catch to surface errors

  // Clear transient error banner on successful tick
  if (_errBannerEl && _errBannerEl.style.display !== 'none') {
    _errBannerEl.style.display = 'none';
  }

  const eng = data.engine || {};
  const risk = data.risk || {};
  const drift = data.drift || {};

  // ── Validate telemetry for physical impossibilities ──
  const sniper = eng.sniper || {};
  const validated_peg = (typeof sniper.peg_ratio === 'number' && sniper.peg_ratio >= 0 && sniper.peg_ratio <= 1)
    ? sniper.peg_ratio : 0.30;
  const gl = eng.greeks_limits || {};
  const port = eng.portfolio || {};

  // ── Engine State Badge ──
  const state = eng.engine_state || 'PAPER_ONLY';
  const badgeEl = document.getElementById('engineBadge');
  if (state === 'LIVE') {
    badgeEl.textContent = 'LIVE'; badgeEl.className = 'engine-badge badge-live';
  } else if (state === 'HALTED') {
    badgeEl.textContent = 'HALTED'; badgeEl.className = 'engine-badge badge-halt';
  } else {
    badgeEl.textContent = 'PAPER'; badgeEl.className = 'engine-badge badge-paper';
  }

  // ── Q1: Volatility Surface ──
  const volCnn = data.vol_cnn || {};
  // IV grid (render 4x5 placeholder if no real data)
  renderIVGrid();

  // ── Q2: Execution Sniper ──
  setIfChanged('ordPlaced', sniper.orders_placed || 0);
  setIfChanged('ordFilled', sniper.orders_filled || 0);
  setIfChanged('ordPaper', sniper.orders_paper || 0);
  const fr = ((sniper.fill_rate || 0) * 100).toFixed(0) + '%';
  setIfChanged('fillRate', fr);
  setIfChanged('sniperState', sniper.state || 'PAPER_ONLY');

  setIfChanged('pegRatio', validated_peg.toFixed(2));
  setIfChanged('maxSpread', (sniper.max_spread_pct || 2.0).toFixed(1) + '%');
  setIfChanged('minOI', sniper.min_oi || 500);
  setIfChanged('pegPct', (validated_peg * 100).toFixed(0) + '%');

  // Peg marker position
  const pegMarker = document.getElementById('pegMarker');
  if (pegMarker) pegMarker.style.left = (validated_peg * 100) + '%';

  // CVaR
  const cvar = eng.cvar || {};
  setIfChanged('cvarEquity', fmt(cvar.portfolio_equity || 1000000));
  setIfChanged('cvarRisk', ((cvar.max_risk_pct || 0.02) * 100).toFixed(1) + '%');

  // ── Q3: Risk Governance ──
  // Delta gauge
  const dRaw = safeNum(gl.net_delta);
  const dMaxRaw = safeNum(gl.max_net_delta);
  if (dRaw === null || dMaxRaw === null) {
    setIfChanged('deltaVal', '\u2014 / \u2014');
    const dg = document.getElementById('deltaGauge');
    if (dg) { dg.style.width = '0%'; dg.style.background = 'var(--muted)'; }
  } else {
    const dVal = Math.abs(dRaw), dMax = dMaxRaw || 50;
    const dPct = pct(dVal, dMax);
    setIfChanged('deltaVal', `${fmtD(dVal)} / ${fmtD(dMax,1)}`);
    const dg = document.getElementById('deltaGauge');
    if (dg) { dg.style.width = dPct+'%'; dg.style.background = gaugeColor(dPct); }
  }

  // Gamma gauge
  const gRaw = safeNum(gl.net_gamma);
  const gMaxRaw = safeNum(gl.max_net_gamma);
  if (gRaw === null || gMaxRaw === null) {
    setIfChanged('gammaVal', '\u2014 / \u2014');
    const gg = document.getElementById('gammaGauge');
    if (gg) { gg.style.width = '0%'; gg.style.background = 'var(--muted)'; }
  } else {
    const gVal = Math.abs(gRaw), gMax = gMaxRaw || 5;
    const gPct = pct(gVal, gMax);
    setIfChanged('gammaVal', `${fmtD(gVal,5)} / ${fmtD(gMax,1)}`);
    const gg = document.getElementById('gammaGauge');
    if (gg) { gg.style.width = gPct+'%'; gg.style.background = gaugeColor(gPct); }
  }

  // Vega gauge
  const vRaw = safeNum(gl.net_vega);
  const vMaxRaw = safeNum(gl.max_net_vega);
  if (vRaw === null || vMaxRaw === null) {
    setIfChanged('vegaVal', '\u2014 / \u2014');
    const vg = document.getElementById('vegaGauge');
    if (vg) { vg.style.width = '0%'; vg.style.background = 'var(--muted)'; }
  } else {
    const vVal = Math.abs(vRaw), vMax = vMaxRaw || 200;
    const vPct = pct(vVal, vMax);
    setIfChanged('vegaVal', `${fmtD(vVal)} / ${fmtD(vMax,1)}`);
    const vg = document.getElementById('vegaGauge');
    if (vg) { vg.style.width = vPct+'%'; vg.style.background = gaugeColor(vPct); }
  }

  // Circuit breaker
  const cb = drift.circuit_broken || false;
  const cpill = document.getElementById('circuitPill');
  if (cb) {
    cpill.className = 'circuit-pill circuit-trip';
    cpill.innerHTML = '<span>●</span> Circuit TRIPPED';
  } else {
    cpill.className = 'circuit-pill circuit-ok';
    cpill.innerHTML = '<span>●</span> Circuit OK';
  }

  // Risk manager
  setIfChanged('riskPnl', fmt(risk.pnl_today || 0));
  const pnlColor = (risk.pnl_today || 0) >= 0 ? 'var(--green)' : 'var(--red)';
  document.getElementById('riskPnl').style.color = pnlColor;
  setIfChanged('riskDD', fmtD(risk.drawdown_pct || 0, 2) + '%');
  setIfChanged('riskTrades', risk.trades_today || 0);
  setIfChanged('riskDeployed', fmtD(risk.capital_deployed_pct || 0, 1) + '%');
  setIfChanged('riskPos', `${risk.open_positions || 0} / ${risk.max_positions || 10}`);

  // Kill switch button
  const ks = risk.kill_switch || false;
  const kb = document.getElementById('killBtn');
  if (ks) {
    kb.className = 'kill-btn kill-on';
    kb.textContent = '🛑 KILL SWITCH ON — Click to Resume';
  } else {
    kb.className = 'kill-btn kill-off';
    kb.textContent = '🟢 Trading Active — Click to Emergency Stop';
  }

  // ── Q4: Portfolio & Positions ──
  setIfChanged('portDelta', fmtD(port.net_delta || 0, 2));
  setIfChanged('portGamma', fmtD(port.net_gamma || 0, 5));
  setIfChanged('portTheta', fmtD(port.net_theta || 0, 2));
  const totalPnl = port.total_pnl || 0;
  setIfChanged('portPnl', fmt(totalPnl));
  document.getElementById('portPnl').style.color = totalPnl >= 0 ? 'var(--green)' : 'var(--red)';

  const positions = port.positions || [];
  setIfChanged('posCount', positions.length + ' positions');
  renderPositions(positions);

  } catch(renderErr) { 
    console.error('renderFrame error:', renderErr);
    // Surface persistent render errors to the UI
    if (_errBannerEl) {
      _errBannerEl.style.display = 'block';
      _errBannerEl.textContent = 'Render Error: ' + renderErr.message;
    }
  }
}

// ── Render IV Grid (static placeholder until live data is wired) ──
const _PLACEHOLDER_IV = [
  // 4 rows (0DTE, 7DTE, 14DTE, 30DTE) x 5 cols (10Δp, 25Δp, ATM, 25Δc, 10Δc)
  [0.35, 0.28, 0.22, 0.25, 0.32],
  [0.30, 0.24, 0.18, 0.21, 0.28],
  [0.28, 0.22, 0.16, 0.19, 0.26],
  [0.26, 0.20, 0.15, 0.18, 0.24],
];
let _ivRendered = false;
function renderIVGrid() {
  if (_ivRendered) return;
  _ivRendered = true;
  const grid = document.getElementById('ivGrid');
  grid.innerHTML = '';
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 5; c++) {
      const nv = _PLACEHOLDER_IV[r][c];
      const cell = document.createElement('div');
      cell.className = 'iv-cell';
      cell.style.background = ivColor(nv);
      cell.style.color = nv > 0.5 ? '#fff' : 'var(--text)';
      cell.textContent = (nv * 100).toFixed(0) + '%';
      cell.title = `Row ${r} Col ${c}: ${(nv*100).toFixed(1)}% IV (placeholder)`;
      grid.appendChild(cell);
    }
  }
}

// ── Render Positions Table ──
function renderPositions(positions) {
  const table = document.getElementById('posTable');
  const empty = document.getElementById('posEmpty');
  const body  = document.getElementById('posBody');

  if (!positions.length) {
    table.style.display = 'none';
    empty.style.display = 'flex';
    return;
  }
  table.style.display = 'table';
  empty.style.display = 'none';

  // Cache key includes expiry to prevent mismatched row updates
  const posKey = positions.map(p => p.strike + ':' + (p.expiry||'') + ':' + p.opt_type + ':' + p.lots).join('|');
  if (_prev._posKey === posKey) {
    // Update LTP and PnL only
    positions.forEach((p, i) => {
      const row = body.rows[i];
      if (!row) return;
      row.cells[5].textContent = fmtD(p.current_ltp);
      row.cells[6].textContent = fmtD(p.delta, 3);
      row.cells[7].textContent = fmtD(p.gamma, 5);
      const pnl = p.current_pnl || 0;
      row.cells[8].textContent = fmt(pnl);
      row.cells[8].style.color = pnl >= 0 ? 'var(--green)' : 'var(--red)';
    });
    return;
  }
  _prev._posKey = posKey;

  body.innerHTML = positions.map(p => {
    const pnl = p.current_pnl || 0;
    const pc = pnl >= 0 ? 'var(--green)' : 'var(--red)';
    const tc = p.opt_type === 'CE' ? 'var(--green)' : 'var(--red)';
    return `<tr>
      <td style="color:${tc};font-weight:700">${p.opt_type}</td>
      <td>${fmtD(p.strike,0)}</td>
      <td style="color:var(--muted);font-size:10px">${p.expiry || '--'}</td>
      <td>${p.lots}</td>
      <td>${fmtD(p.premium_paid)}</td>
      <td>${fmtD(p.current_ltp)}</td>
      <td>${fmtD(p.delta,3)}</td>
      <td>${fmtD(p.gamma,5)}</td>
      <td style="color:${pc};font-weight:600">${fmt(pnl)}</td>
    </tr>`;
  }).join('');
}

// ── WebSocket Connection ──
function connectWS() {
  const ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    document.getElementById('wsDot').className = 'ws-dot connected';
    document.getElementById('wsLabel').textContent = 'Live';
    _wsReconnectDelay = 1000;
  };

  ws.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data);
      // Use requestAnimationFrame for smooth rendering
      if (_pendingData === null) {
        requestAnimationFrame(() => {
          renderFrame(_pendingData || data);
        });
      }
      _pendingData = data;
    } catch(err) { console.error('WS message parse error:', err); }
  };

  ws.onclose = () => {
    document.getElementById('wsDot').className = 'ws-dot disconnected';
    document.getElementById('wsLabel').textContent = 'Reconnecting...';
    // Exponential backoff: 1s → 2s → 4s → max 10s
    setTimeout(connectWS, _wsReconnectDelay);
    _wsReconnectDelay = Math.min(10000, _wsReconnectDelay * 2);
  };

  ws.onerror = (e) => { console.error('WebSocket error:', e); };
}

// ── Kill Switch Toggle (atomic: single POST, no TOCTOU race) ──
let _killToggling = false;  // debounce guard
async function toggleKill() {
  if (_killToggling) return;  // prevent double-click
  _killToggling = true;
  const btn = document.getElementById('killBtn');
  const origText = btn.textContent;
  btn.textContent = '⏓ Processing...';
  btn.disabled = true;
  try {
    // Single atomic POST — the server decides the toggle direction
    await fetch(`${API}/risk/kill-switch/toggle`, {method:'POST'});
  } catch(e) {
    console.error('Kill switch toggle error:', e);
    btn.textContent = origText;  // restore on error
  } finally {
    btn.disabled = false;
    _killToggling = false;
    // Next telemetry frame will update the button state
  }
}

// ── Init ──
(function init() {
  renderIVGrid();
  connectWS();

  // Periodic frame pump for pending data
  setInterval(() => {
    if (_pendingData) {
      renderFrame(_pendingData);
    }
  }, FRAME_INTERVAL);
})();
</script>
</body>
</html>"""


@router.get("/command-center", response_class=HTMLResponse)
async def command_center():
    """Serve the real-time Command Center dashboard."""
    return HTMLResponse(content=COMMAND_CENTER_HTML)
