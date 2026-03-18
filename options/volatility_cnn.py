"""
options/volatility_cnn.py  — AlphaYantra v9
──────────────────────────────────────────────────────
Volatility Surface CNN — Phase 2 of the ML Ensemble.

Architecture:
  Input:  (batch, 1, 4, 5)  — normalised IV grid [0,1]
  Conv2D(1→16, 3×3, ReLU, pad=1)
  MaxPool2D(2,2)             → (batch, 16, 2, 2)
  Conv2D(16→32, 2×2, ReLU)  → (batch, 32, 1, 1)
  Flatten                    → (batch, 32)
  Dense(32→16, GELU)
  Head 1 → Dense(16→1, Sigmoid)  fear_score  ∈ [0,1]
  Head 2 → Dense(16→1, Tanh)     skew_dir    ∈ [-1,1]

Purpose:
  Slides a 3×3 spatial filter over the 4×5 vol surface to detect:
    - Skew steepening         (put wing elevated vs calls)
    - Term structure inversions (front > back)
    - Volatility smile shape changes

Outputs:
  fear_score: 0 = flat surface (calm), 1 = steep stress surface
  skew_dir:  +1 = put skew dominant (bearish), -1 = call skew (bullish)

The CNN output feeds the Meta-Learner as two calibrated features.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from loguru import logger
from typing import Optional

MODEL_DIR = Path("models/saved")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CNN_MODEL_PATH = MODEL_DIR / "vol_cnn.pt"


# ─────────────────────────────────────────────────────────────────────────────
# Model Definition
# ─────────────────────────────────────────────────────────────────────────────

class VolatilityCNN(nn.Module):
    """
    Lightweight 2D CNN for the 4×5 Implied Volatility surface.

    Input tensor: (batch, 1, 4, 5)  — single-channel IV grid
    """

    def __init__(self):
        super().__init__()

        # ── Spatial feature extractor ─────────────────────────────────────
        # padding=1 preserves spatial size through first conv
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=16,
            kernel_size=3, padding=1
        )   # → (B, 16, 4, 5)
        self.gelu  = nn.GELU()
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)   # → (B, 16, 2, 2)

        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32,
            kernel_size=2
        )   # → (B, 32, 1, 1)
        self.bn    = nn.BatchNorm2d(32)

        # ── Classification heads ──────────────────────────────────────────
        self.fc    = nn.Linear(32, 16)
        self.drop  = nn.Dropout(0.25)

        self.head_fear = nn.Linear(16, 1)   # fear_score [0,1]
        self.head_skew = nn.Linear(16, 1)   # skew_dir   [-1,1]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, 1, 4, 5) float tensor — normalised IV grid

        Returns:
            (fear_score, skew_dir)  both shape (batch,)
        """
        x = self.gelu(self.conv1(x))   # (B, 16, 4, 5)
        x = self.pool(x)               # (B, 16, 2, 2)
        x = self.gelu(self.bn(self.conv2(x)))  # (B, 32, 1, 1)
        x = x.view(x.size(0), -1)     # (B, 32)
        x = self.drop(self.gelu(self.fc(x)))   # (B, 16)

        fear_score = torch.sigmoid(self.head_fear(x)).squeeze(1)   # (B,)
        skew_dir   = torch.tanh(self.head_skew(x)).squeeze(1)      # (B,)
        return fear_score, skew_dir


# ─────────────────────────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────────────────────────

class VolatilityCNNTrainer:
    """
    Trains VolatilityCNN on historical IV grids.

    Labels (self-supervised from the grid):
      fear_score target: max(grid) — high max IV = fear
      skew_dir target:   col1_avg - col3_avg (put wing − call wing)
                         +1 = dominant put skew, -1 = call skew

    Usage:
        trainer = VolatilityCNNTrainer()
        grids   = [build_volatility_grid(chain) for chain in historical_chains]
        trainer.fit(grids, epochs=50)
        trainer.save()
    """

    def __init__(self, lr: float = 1e-3, device: str = "cpu"):
        self.device = torch.device(device)
        self.model  = VolatilityCNN().to(self.device)
        self.opt    = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn_bce  = nn.BCELoss()
        self.loss_fn_mse  = nn.MSELoss()

    def _make_labels(self, grids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Auto-generate targets from the grid structure."""
        B = grids.shape[0]
        # fear_score: normalise max IV across the surface to [0,1]
        fear = np.clip(grids.max(axis=(1, 2)) / 1.0, 0, 1)   # already [0,1] normalised

        # skew_dir: put wing (col 1 = 25Δ put) minus call wing (col 3 = 25Δ call)
        # average across all maturities, then clip to [-1,1]
        skew = np.clip(
            grids[:, :, 1].mean(axis=1) - grids[:, :, 3].mean(axis=1),
            -1, 1
        )
        return fear.astype(np.float32), skew.astype(np.float32)

    def fit(
        self,
        grids:   list[np.ndarray],   # list of (4,5) arrays
        epochs:  int = 50,
        batch:   int = 32,
    ) -> list[float]:
        """
        Train the CNN on a list of historical vol grids.
        Returns the list of per-epoch losses.
        """
        if not grids:
            logger.warning("VolatilityCNN: no grids to train on")
            return []

        # Stack to (N, 1, 4, 5)
        X = np.stack(grids, axis=0)[:, np.newaxis, :, :]   # (N,1,4,5)
        fear_labels, skew_labels = self._make_labels(X[:, 0, :, :])

        X_t     = torch.tensor(X,           dtype=torch.float32).to(self.device)
        fear_t  = torch.tensor(fear_labels, dtype=torch.float32).to(self.device)
        skew_t  = torch.tensor(skew_labels, dtype=torch.float32).to(self.device)

        N       = X_t.size(0)
        losses  = []
        self.model.train()

        for epoch in range(epochs):
            perm = torch.randperm(N)
            epoch_loss = 0.0
            batches    = 0

            for start in range(0, N, batch):
                idx  = perm[start:start + batch]
                xb   = X_t[idx]
                fb   = fear_t[idx]
                sb   = skew_t[idx]

                self.opt.zero_grad()
                pred_fear, pred_skew = self.model(xb)
                loss = (
                    self.loss_fn_bce(pred_fear, fb) +
                    self.loss_fn_mse(pred_skew, sb)
                )
                loss.backward()
                self.opt.step()

                epoch_loss += loss.item()
                batches    += 1

            avg_loss = epoch_loss / max(batches, 1)
            losses.append(avg_loss)
            if epoch % 10 == 0:
                logger.info(f"VolatilityCNN epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}")

        logger.success(f"VolatilityCNN training complete — final loss {losses[-1]:.4f}")
        return losses

    def save(self, path: Path = CNN_MODEL_PATH):
        torch.save(self.model.state_dict(), path)
        logger.info(f"VolatilityCNN saved → {path}")

    def load(self, path: Path = CNN_MODEL_PATH) -> bool:
        if not path.exists():
            return False
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        logger.info(f"VolatilityCNN loaded ← {path}")
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Inference wrapper
# ─────────────────────────────────────────────────────────────────────────────

class VolatilityCNNInference:
    """
    Thin wrapper for real-time inference.

    Usage:
        cnn = VolatilityCNNInference()
        cnn.load()
        grid = build_volatility_grid(live_chain)
        result = cnn.predict(grid)
        # result: {"fear_score": 0.72, "skew_dir": 0.45, "regime": "FEAR"}
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.model  = VolatilityCNN().to(self.device)
        self.model.eval()
        self._loaded = False

    def load(self, path: Path = CNN_MODEL_PATH) -> bool:
        if not path.exists():
            logger.warning(f"VolatilityCNN: model file not found at {path}. "
                           "Running with random weights until trained.")
            return False
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
        self._loaded = True
        logger.info(f"VolatilityCNN loaded from {path}")
        return True

    def predict(self, grid: np.ndarray) -> dict:
        """
        Args:
            grid: np.ndarray of shape (4, 5) — normalised IV surface

        Returns:
            {
              "fear_score": float ∈ [0,1],
              "skew_dir":   float ∈ [-1,1],
              "regime":     str,
              "loaded":     bool,   # whether trained weights were loaded
            }
        """
        if grid.shape != (4, 5):
            logger.warning(f"VolatilityCNN: unexpected grid shape {grid.shape}; padding to (4,5)")
            g = np.zeros((4, 5), dtype=np.float32)
            r = min(grid.shape[0], 4)
            c = min(grid.shape[1], 5)
            g[:r, :c] = grid[:r, :c]
            grid = g

        x = torch.tensor(
            grid[np.newaxis, np.newaxis, :, :],   # (1,1,4,5)
            dtype=torch.float32,
        ).to(self.device)

        with torch.no_grad():
            fear_score, skew_dir = self.model(x)

        fs = float(fear_score.item())
        sd = float(skew_dir.item())

        # Regime classification
        if fs > 0.65 and sd > 0.2:
            regime = "PUT_SKEW_FEAR"    # vol surface stressed + put-heavy
        elif fs > 0.65:
            regime = "FEAR"             # high vol but symmetric
        elif fs < 0.3 and abs(sd) < 0.1:
            regime = "CALM"             # flat surface
        elif sd < -0.2:
            regime = "CALL_SKEW"        # call wing elevated — bullish rush
        else:
            regime = "NORMAL"

        return {
            "fear_score": round(fs, 4),
            "skew_dir":   round(sd, 4),
            "regime":     regime,
            "loaded":     self._loaded,
        }

    def predict_batch(self, grids: list[np.ndarray]) -> list[dict]:
        """Batch inference for historical backtest."""
        return [self.predict(g) for g in grids]
