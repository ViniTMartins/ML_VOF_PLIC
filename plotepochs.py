import numpy as np
import pandas as pd
import torch
import os
import matplotlib.pyplot as plt

# IMPORTANT: Replace 'your_original_filename' with the actual name of your main script
from AItest import PatchCNN, predict_from_patch


def evaluate_checkpoint(model, df, checkpoint_path):
    """Loads a specific checkpoint and calculates errors against the provided dataframe."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    l2_errors = []
    linf_errors = []

    device = torch.device("cpu")

    for _, row in df.iterrows():
        patch = [
            row["v00"], row["v01"], row["v02"],
            row["v10"], row["v11"], row["v12"],
            row["v20"], row["v21"], row["v22"]
        ]

        # Predict
        px, py = predict_from_patch(model, patch, device)

        # Ground truth
        tx = row["normalx"]
        ty = row["normaly"]

        # Errors
        dx = px - tx
        dy = py - ty

        err_l2 = np.sqrt(dx ** 2 + dy ** 2)
        err_linf = max(abs(dx), abs(dy))

        l2_errors.append(err_l2)
        linf_errors.append(err_linf)

    mean_l2 = np.mean(l2_errors)
    max_linf = np.max(linf_errors)

    return mean_l2, max_linf


def plot_epoch_trends(csv_path, max_epochs, base_checkpoint_name="checkpoint"):
    # 1. Load and prep the chosen dataset ONCE to save time
    print(f"Loading validation file: {csv_path}...")
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df['v00'] != -1]
    df = df[df['v01'] != -1]
    df = df[df['v02'] != -1]
    df = df[df['v10'] != -1]
    df = df[df['v11'] != -1]
    df = df[df['v12'] != -1]
    df = df[df['v20'] != -1]
    df = df[df['v21'] != -1]
    df = df[df['v22'] != -1]
    df = df.dropna()

    model = PatchCNN()

    epochs = []
    mean_l2_history = []
    max_linf_history = []

    # 2. Loop through all expected checkpoints
    print("Evaluating epochs...")
    for epoch in range(1, max_epochs + 1):
        ckpt_path = f"out/{base_checkpoint_name}_epoch_{epoch:02d}.pth"

        if os.path.exists(ckpt_path):
            mean_l2, max_linf = evaluate_checkpoint(model, df, ckpt_path)

            epochs.append(epoch)
            mean_l2_history.append(mean_l2)
            max_linf_history.append(max_linf)
            print(f"Epoch {epoch:02d} | Mean L2: {mean_l2:.6f} | Max L∞: {max_linf:.6f}")
        else:
            print(f"Warning: {ckpt_path} not found. Stopping evaluation.")
            break

    # 3. Plotting
    if not epochs:
        print("No checkpoints found to plot!")
        return

    plt.figure(figsize=(12, 5))

    # Graph 1: Average L2 Error vs Epochs
    plt.subplot(1, 2, 1)
    plt.plot(epochs, mean_l2_history, marker='o', color='steelblue', linewidth=2)
    plt.title("Average Error (Mean L2) vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Mean L2 Error")
    plt.xticks(epochs)  # Show all epoch numbers on X-axis
    plt.grid(True, alpha=0.3)

    # Graph 2: Max Infinity Error vs Epochs
    plt.subplot(1, 2, 2)
    plt.plot(epochs, max_linf_history, marker='s', color='darkred', linewidth=2)
    plt.title("Max $L_\\infty$ Error vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Max $L_\\infty$ Error")
    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save and show
    save_path = "epoch_error_trends.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nGraphs saved to {save_path}")
    plt.show()


if __name__ == "__main__":
    # --- CONFIGURATION ---
    # Choose which file to run through here
    TARGET_CSV_FILE = "sin.csv"

    # Set this to the number of epochs you trained for
    TOTAL_EPOCHS = 500

    plot_epoch_trends(csv_path=TARGET_CSV_FILE, max_epochs=TOTAL_EPOCHS)
