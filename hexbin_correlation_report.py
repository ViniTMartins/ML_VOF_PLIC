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
CNN_CHECKPOINT_DIR = "C:\\aulas\\C\\IC-VOF-PLIC-alt\\IC-VOF-PLIC-alt\\out"
MLP_CHECKPOINT_DIR = "C:\\aulas\\C\\IC-VOF-PLIC-alt\\IC-VOF-PLIC-alt\\New_PatchCNN\\out"

# Basename used in checkpoint_path before "_epoch_NN.pth" was appended
# (this is the "checkpoint" in "out/checkpoint_epoch_01.pth")
CNN_CHECKPOINT_PREFIX = "checkpoint"
MLP_CHECKPOINT_PREFIX = "checkpoint"

# ---- Dataset config ----
# Point these at separate train/val/test CSVs if you have them. If a path doesn't
# exist, FALLBACK_CSV is loaded once and split 70/15/15 (fixed seed) instead, so
# the script still runs even if you only have one file.
TRAIN_CSV = "data.csv"
VAL_CSV = "validation.csv"
TEST_CSV = "sin.csv"
FALLBACK_CSV = "data.csv"
SPLIT_SEED = 42
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train, val, test

OUTPUT_PATH = "hexbin_correlation_report.png"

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


def load_latest_model(model_class, checkpoint_dir, prefix="checkpoint", device="cpu"):
    """Load the highest-epoch checkpoint found for inference."""
    pattern = os.path.join(checkpoint_dir, f"{prefix}_epoch_*.pth")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No checkpoints found matching: {pattern}")

    files.sort(key=_epoch_from_filename)
    latest = files[min(79, len(files) - 1)]
    ck = torch.load(latest, map_location=device)

    model = model_class().to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, latest, ck.get("epoch", _epoch_from_filename(latest))


def _read_csv_as_xy(csv_path):
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.replace(-1, 0)
    df = df.dropna()
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COLS].values.astype(np.float32)
    return X, y


def load_datasets():
    """
    Returns a dict {"train": (X, y), "val": (X, y), "test": (X, y)}.

    Uses TRAIN_CSV/VAL_CSV/TEST_CSV if all three exist on disk. Otherwise falls
    back to loading FALLBACK_CSV once and splitting it 70/15/15 with a fixed
    seed, so train/val/test are reproducible and never overlap.
    """
    have_separate_files = all(os.path.exists(p) for p in (TRAIN_CSV, VAL_CSV, TEST_CSV))

    if have_separate_files:
        return {
            "train": _read_csv_as_xy(TRAIN_CSV),
            "val": _read_csv_as_xy(VAL_CSV),
            "test": _read_csv_as_xy(TEST_CSV),
        }

    print(f"Separate train/val/test CSVs not found — splitting '{FALLBACK_CSV}' "
          f"{int(SPLIT_FRACTIONS[0]*100)}/{int(SPLIT_FRACTIONS[1]*100)}/{int(SPLIT_FRACTIONS[2]*100)} "
          f"with seed={SPLIT_SEED}.")

    X, y = _read_csv_as_xy(FALLBACK_CSV)
    n = len(X)
    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(n)

    n_train = int(n * SPLIT_FRACTIONS[0])
    n_val = int(n * SPLIT_FRACTIONS[1])

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    return {
        "train": (X[train_idx], y[train_idx]),
        "val": (X[val_idx], y[val_idx]),
        "test": (X[test_idx], y[test_idx]),
    }


def predict_batch(model, X, device):
    model.eval()
    with torch.no_grad():
        xb = torch.tensor(X).view(-1, 1, 3, 3).to(device)
        preds = model(xb).cpu().numpy()
    return preds


def angle_deg(x, y):
    """Angle in [0, 360)."""
    return np.degrees(np.arctan2(y, x)) % 360.0


def circular_mean_rad(angles_rad):
    return np.arctan2(np.mean(np.sin(angles_rad)), np.mean(np.cos(angles_rad)))


def circular_correlation(true_angle_deg, pred_angle_deg):
    """
    Jammalamadaka & SenGupta circular correlation coefficient.
    Ranges roughly [-1, 1]; appropriate for angular data since it accounts
    for wraparound at 360 degrees, unlike a plain Pearson r on raw angles.
    """
    a = np.deg2rad(true_angle_deg)
    b = np.deg2rad(pred_angle_deg)
    a_bar = circular_mean_rad(a)
    b_bar = circular_mean_rad(b)

    sin_a = np.sin(a - a_bar)
    sin_b = np.sin(b - b_bar)

    num = np.sum(sin_a * sin_b)
    den = np.sqrt(np.sum(sin_a ** 2) * np.sum(sin_b ** 2))
    if den < 1e-12:
        return 0.0
    return float(num / den)


def component_pearson_r(y_true, y_pred):
    """Average Pearson r across the normalx/normaly components, as a sanity
    check alongside the circular correlation (this one ignores wraparound,
    so it's only meaningful because normals are unit vectors, not raw angles)."""
    rs = []
    for i in range(y_true.shape[1]):
        if np.std(y_true[:, i]) < 1e-12 or np.std(y_pred[:, i]) < 1e-12:
            continue
        rs.append(np.corrcoef(y_true[:, i], y_pred[:, i])[0, 1])
    return float(np.mean(rs)) if rs else float("nan")


# ============================================================
# MAIN
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---- Latest model weights for inference ----
    cnn_model, cnn_ckpt, cnn_epoch = load_latest_model(PatchCNN, CNN_CHECKPOINT_DIR, CNN_CHECKPOINT_PREFIX, device)
    mlp_model, mlp_ckpt, mlp_epoch = load_latest_model(PatchMLP, MLP_CHECKPOINT_DIR, MLP_CHECKPOINT_PREFIX, device)
    print(f"CNN: inferring with {cnn_ckpt} (epoch {cnn_epoch})")
    print(f"MLP: inferring with {mlp_ckpt} (epoch {mlp_epoch})")

    # ---- Train / val / test datasets ----
    datasets = load_datasets()
    for name, (X, y) in datasets.items():
        print(f"{name}: {len(X)} samples")

    # ============================================================
    # HEXBIN + CORRELATION, one row per dataset split (train/val/test)
    # ============================================================
    split_order = ["train", "val", "test"]
    split_titles = {"train": "Train", "val": "Validation", "test": "Test"}
    model_specs = [("CNN", cnn_model, "steelblue"), ("MLP", mlp_model, "darkorange")]

    fig = plt.figure(figsize=(16, 18))
    fig.suptitle(
        "True vs. Predicted Angle — Train / Validation / Test",
        fontsize=18,
        fontweight="bold",
        y=0.995
    )

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    for row, split in enumerate(split_order):
        X, y = datasets[split]
        true_angle = angle_deg(y[:, 0], y[:, 1])

        for col, (model_name, model, color) in enumerate(model_specs):
            preds = predict_batch(model, X, device)
            pred_angle = angle_deg(preds[:, 0], preds[:, 1])

            r_circ = circular_correlation(true_angle, pred_angle)
            r_comp = component_pearson_r(y, preds)

            ax = fig.add_subplot(gs[row, col])
            ax.scatter(
                true_angle, pred_angle,
                s=12, c=color, alpha=0.35,
                edgecolors="none"
            )

            # Reference diagonal, including wrapped copies so the line doesn't
            # falsely look broken near the 0/360 seam.
            ax.plot([0, 360], [0, 360], "r--", linewidth=1, alpha=0.6)
            ax.plot([0, 360], [-360, 0], "r--", linewidth=1, alpha=0.6)
            ax.plot([0, 360], [360, 720], "r--", linewidth=1, alpha=0.6)

            ax.set_title(
                f"{model_name} — {split_titles[split]} (n={len(X)})\n"
                f"circular r={r_circ:.3f}, component r={r_comp:.10f}"
            )
            ax.set_xlabel("True angle (deg)")
            ax.set_ylabel("Predicted angle (deg)")
            ax.set_xlim(0, 360)
            ax.set_ylim(0, 360)
            ax.grid(True, alpha=0.2)

    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved hexbin correlation report to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
