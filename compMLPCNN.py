"""
CNN vs MLP — Model Comparison Report
=====================================

Generates a single figure with three diagnostics:
  1. Loss per epoch (train vs test) for both models  -> overfitting check
  2. Angular error distribution on the validation set -> accuracy check
  3. Direction "confusion matrix" (binned angle, true vs predicted) -> bias check

This reads loss values directly out of your existing per-epoch checkpoints
(no retraining needed) and runs inference with the latest checkpoint found
for each model.

Update the CONFIG block below to match your actual file layout.
"""

import os
import glob
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================
# CONFIG — edit these to match your setup
# ============================================================

# Folders containing checkpoint_epoch_NN.pth files for each model.
# NOTE: both of your training scripts default checkpoint_path to "out/checkpoint.pth".
# If you trained both models without changing that, they may have written into the
# SAME folder and overwritten each other's checkpoints at matching epoch numbers.
# Point these at wherever your CNN and MLP checkpoints actually live.
CNN_CHECKPOINT_DIR = "../out"
MLP_CHECKPOINT_DIR = "out"

# Basename used in checkpoint_path before "_epoch_NN.pth" was appended
# (this is the "checkpoint" in "out/checkpoint_epoch_01.pth")
CNN_CHECKPOINT_PREFIX = "checkpoint"
MLP_CHECKPOINT_PREFIX = "checkpoint"

VALIDATION_CSV = "validation.csv"

# Number of directional sectors for the confusion matrix.
# 16 bins = 22.5° each. This is roughly the practical ceiling for a heatmap
# that still has readable axis labels — push higher and labels start
# overlapping and most cells go empty for small validation sets.
N_BINS = 16

OUTPUT_PATH = "model_comparison_report.png"

FEATURE_COLS = ["v00", "v01", "v02", "v10", "v11", "v12", "v20", "v21", "v22"]
TARGET_COLS = ["normalx", "normaly"]


# ============================================================
# MODEL DEFINITIONS — must match training exactly
# ============================================================

class PatchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
            #nn.Linear(32 * 2 * 2, 64),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.net(x)
        x = x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)
        return x


class PatchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.net(x)
        x = x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)
        return x


# ============================================================
# HELPERS
# ============================================================

def _epoch_from_filename(path):
    match = re.search(r"_epoch_(\d+)\.pth$", os.path.basename(path))
    if not match:
        raise ValueError(f"Could not parse epoch number from {path}")
    return int(match.group(1))


def load_loss_history(checkpoint_dir, prefix="checkpoint"):
    """Read train/test loss out of every per-epoch checkpoint, no retraining needed."""
    pattern = os.path.join(checkpoint_dir, f"{prefix}_epoch_*.pth")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No checkpoints found matching: {pattern}")

    history = []
    for f in files:
        ck = torch.load(f, map_location="cpu")
        history.append({
            "epoch": ck.get("epoch", _epoch_from_filename(f)),
            "train_loss": ck["train_loss"],
            "test_loss": ck["test_loss"],
        })
    history.sort(key=lambda d: d["epoch"])
    return history


def load_latest_model(model_class, checkpoint_dir, prefix="checkpoint", device="cpu"):
    """Load the highest-epoch checkpoint found for inference."""
    pattern = os.path.join(checkpoint_dir, f"{prefix}_epoch_*.pth")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No checkpoints found matching: {pattern}")

    files.sort(key=_epoch_from_filename)
    latest = files[-1]
    ck = torch.load(latest, map_location=device)

    model = model_class().to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, latest, ck.get("epoch", _epoch_from_filename(latest))


def load_validation(csv_path):
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.replace(-1, 0)
    df = df.dropna()
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COLS].values.astype(np.float32)
    return X, y


def predict_batch(model, X, device):
    model.eval()
    with torch.no_grad():
        xb = torch.tensor(X).view(-1, 1, 3, 3).to(device)
        preds = model(xb).cpu().numpy()
    return preds


def angle_deg(x, y):
    """Angle in [0, 360)."""
    return np.degrees(np.arctan2(y, x)) % 360.0


def angular_error_deg(true_angle, pred_angle):
    """Smallest signed difference between two angles, returned as absolute degrees in [0, 180]."""
    diff = (pred_angle - true_angle + 180.0) % 360.0 - 180.0
    return np.abs(diff)


def bin_angles(angles_deg, n_bins):
    bin_width = 360.0 / n_bins
    return (np.floor(angles_deg / bin_width).astype(int)) % n_bins


def build_confusion_matrix(true_bins, pred_bins, n_bins):
    cm = np.zeros((n_bins, n_bins), dtype=int)
    np.add.at(cm, (true_bins, pred_bins), 1)
    return cm


# ============================================================
# MAIN
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---- Loss histories (read straight from existing checkpoints) ----
    cnn_hist = load_loss_history(CNN_CHECKPOINT_DIR, CNN_CHECKPOINT_PREFIX)
    mlp_hist = load_loss_history(MLP_CHECKPOINT_DIR, MLP_CHECKPOINT_PREFIX)

    # ---- Latest model weights for inference ----
    cnn_model, cnn_ckpt, cnn_epoch = load_latest_model(PatchCNN, CNN_CHECKPOINT_DIR, CNN_CHECKPOINT_PREFIX, device)
    mlp_model, mlp_ckpt, mlp_epoch = load_latest_model(PatchMLP, MLP_CHECKPOINT_DIR, MLP_CHECKPOINT_PREFIX, device)
    print(f"CNN: inferring with {cnn_ckpt} (epoch {cnn_epoch})")
    print(f"MLP: inferring with {mlp_ckpt} (epoch {mlp_epoch})")

    # ---- Validation inference ----
    X_val, y_val = load_validation(VALIDATION_CSV)
    cnn_preds = predict_batch(cnn_model, X_val, device)
    mlp_preds = predict_batch(mlp_model, X_val, device)

    true_angle = angle_deg(y_val[:, 0], y_val[:, 1])
    cnn_angle = angle_deg(cnn_preds[:, 0], cnn_preds[:, 1])
    mlp_angle = angle_deg(mlp_preds[:, 0], mlp_preds[:, 1])

    cnn_err = angular_error_deg(true_angle, cnn_angle)
    mlp_err = angular_error_deg(true_angle, mlp_angle)

    # ---- Confusion matrices ----
    true_bins = bin_angles(true_angle, N_BINS)
    cnn_bins = bin_angles(cnn_angle, N_BINS)
    mlp_bins = bin_angles(mlp_angle, N_BINS)

    cnn_cm = build_confusion_matrix(true_bins, cnn_bins, N_BINS)
    mlp_cm = build_confusion_matrix(true_bins, mlp_bins, N_BINS)

    # ============================================================
    # PLOT
    # ============================================================
    fig = plt.figure(figsize=(14, 14))
    fig.suptitle("CNN vs MLP — Model Comparison Report", fontsize=16, fontweight="bold", y=0.995)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3, height_ratios=[1, 1, 1.3])

    # --- 1. Loss curves (overfitting check) ---
    ax1 = fig.add_subplot(gs[0, :])
    cnn_epochs = [h["epoch"] for h in cnn_hist]
    mlp_epochs = [h["epoch"] for h in mlp_hist]
    ax1.plot(cnn_epochs, [h["train_loss"] for h in cnn_hist], color="steelblue", label="CNN train")
    ax1.plot(cnn_epochs, [h["test_loss"] for h in cnn_hist], color="steelblue", linestyle="--", label="CNN test")
    ax1.plot(mlp_epochs, [h["train_loss"] for h in mlp_hist], color="darkorange", label="MLP train")
    ax1.plot(mlp_epochs, [h["test_loss"] for h in mlp_hist], color="darkorange", linestyle="--", label="MLP test")
    ax1.set_title("Loss per Epoch (train vs test)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_yscale("log")
    ax1.legend(ncol=4, fontsize=9)
    ax1.grid(True, alpha=0.3)

    # --- 2. Angular error distribution ---
    ax2 = fig.add_subplot(gs[1, :])
    max_err = max(cnn_err.max(), mlp_err.max(), 1.0)
    bins = np.linspace(0, max_err, 60)
    ax2.hist(cnn_err, bins=bins, alpha=0.55, color="steelblue",
             label=f"CNN (mean={cnn_err.mean():.2f}°, median={np.median(cnn_err):.2f}°)")
    ax2.hist(mlp_err, bins=bins, alpha=0.55, color="darkorange",
             label=f"MLP (mean={mlp_err.mean():.2f}°, median={np.median(mlp_err):.2f}°)")
    ax2.axvline(cnn_err.mean(), color="steelblue", linestyle="--", linewidth=1.5)
    ax2.axvline(mlp_err.mean(), color="darkorange", linestyle="--", linewidth=1.5)
    ax2.set_title("Angular Error Distribution (validation set)")
    ax2.set_xlabel("Angular error (degrees)")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # --- 3. Direction confusion matrices ---
    ax3 = fig.add_subplot(gs[2, 0])
    im3 = ax3.imshow(cnn_cm, cmap="Blues")
    ax3.set_title(f"CNN — Direction Confusion Matrix ({N_BINS} bins)")
    ax3.set_xlabel("Predicted bin")
    ax3.set_ylabel("True bin")
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    ax4 = fig.add_subplot(gs[2, 1])
    im4 = ax4.imshow(mlp_cm, cmap="Oranges")
    ax4.set_title(f"MLP — Direction Confusion Matrix ({N_BINS} bins)")
    ax4.set_xlabel("Predicted bin")
    ax4.set_ylabel("True bin")
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved report to {OUTPUT_PATH}")

    print("\n=== Summary ===")
    print(f"CNN | mean ang err: {cnn_err.mean():.3f}°  median: {np.median(cnn_err):.3f}°  max: {cnn_err.max():.3f}°")
    print(f"MLP | mean ang err: {mlp_err.mean():.3f}°  median: {np.median(mlp_err):.3f}°  max: {mlp_err.max():.3f}°")


if __name__ == "__main__":
    main()
