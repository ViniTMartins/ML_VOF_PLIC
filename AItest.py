import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import csv
import time
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ============================================================
# 1. DATASET
# ============================================================

class PatchDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        # Replace inf with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.replace(-1,0)

        # Drop any rows containing NaN
        df = df.dropna()

        # 9 input features = 3×3 patch
        feature_cols = [
            "v00", "v01", "v02",
            "v10", "v11", "v12",
            "v20", "v21", "v22"
        ]
        X = df[feature_cols].values.astype(np.float32)

        # ---- Choose your target here ----
        # Predict normal vector (2 outputs)
        y = df[["normalx", "normaly"]].values.astype(np.float32)

        self.X = torch.tensor(X).view(-1, 1, 3, 3)
        self.y = torch.tensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================
# 2. CNN MODEL — multiple outputs
# ============================================================

# class PatchCNN(nn.Module):
#     def __init__(self):
#         super().__init__()
# 
#         self.net = nn.Sequential(
#             nn.Conv2d(1, 32, kernel_size=3),
#             nn.ReLU(),
#             nn.Flatten(),
#             #nn.Linear(32 * 2 * 2, 64),
#             nn.Linear(32, 64),
#             nn.ReLU(),
#             nn.Linear(64, 2)   # TWO outputs: normalx, normaly
#         )

class PatchCNN(nn.Module):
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
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.net(x)
        x = x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)
        # Retorna o vetor normalizado
        return x







# ============================================================
# 3. TRAINING LOOP
# ============================================================

def train_model(csv_path, epochs=30, batch_size=64, lr=1e-3, checkpoint_path="out/checkpoint.pth"):
    dataset = PatchDataset(csv_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, test_size])

    #train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    #test_loader  = DataLoader(test_ds, batch_size=batch_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, num_workers=4, pin_memory=True)

    #model = PatchCNN()
    model = PatchCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    #scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    loss_fn = nn.MSELoss()

    start_epoch = 1

    # 🔹 Load checkpoint if exists
    if os.path.exists(checkpoint_path):
        print("Loading checkpoint...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss = 0.0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            preds = model(X)
            loss = loss_fn(preds, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Evaluation
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for X, y in test_loader:
                X = X.to(device)
                y = y.to(device)
                preds = model(X)
                test_loss += loss_fn(preds, y).item()

        train_avg = train_loss / len(train_loader)
        test_avg = test_loss / len(test_loader)

        scheduler.step(test_avg)

        print(f"Epoch {epoch:02d} | Train: {train_avg:.6f} | Test: {test_avg:.6f}")

        # 🔹 Save checkpoint every epoch
        epoch_checkpoint = checkpoint_path.replace(".pth", f"_epoch_{epoch:02d}.pth")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_avg,
            "test_loss": test_avg,
        }, epoch_checkpoint)


        #torch.save({
        #    "epoch": epoch,
        #    "model_state_dict": model.state_dict(),
        #    "optimizer_state_dict": optimizer.state_dict(),
        #    "train_loss": train_avg,
        #    "test_loss": test_avg,
        #}, checkpoint_path)

    return model, device


# ============================================================
# 4. PREDICT ON A NEW 3×3 PATCH
# ============================================================

def predict_from_patch(model, patch9, device):
    arr = torch.tensor(patch9, dtype=torch.float32).view(1, 1, 3, 3).to(device)
    model.eval()
    with torch.no_grad():
        pred = model(arr).cpu().numpy().reshape(-1)
    return pred[0], pred[1]


def execAI():
    model, device = train_model("data.csv", epochs=500)

    df = pd.read_csv("validation.csv")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.replace(-1, 0)
    df = df.dropna()

    l2_errors = []
    linf_errors = []
    prediction_times = []

    for _, row in df.iterrows():
        patch = [
            row["v00"], row["v01"], row["v02"],
            row["v10"], row["v11"], row["v12"],
            row["v20"], row["v21"], row["v22"]
        ]

        start = time.perf_counter()
        px, py = predict_from_patch(model, patch, device)
        end = time.perf_counter()

        prediction_times.append(end - start)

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

        if np.isnan(px) or np.isnan(py):
            print("Prediction is NaN")
            print("Patch:", patch)

        if np.isnan(tx) or np.isnan(ty):
            print("Ground truth is NaN at index")

        if np.isnan(err_l2):
            print("Error became NaN")
            print("dx:", dx, "dy:", dy)

    # Final aggregated metrics
    mean_l2 = np.mean(l2_errors)
    mean_linf = np.mean(linf_errors)
    max_linf = np.max(linf_errors)
    avg_time = np.mean(prediction_times)

    print("L2:", mean_l2)
    print("Média L∞:", mean_linf)
    print("Max L∞:", max_linf)
    print("Tempo médio por célula (s):", avg_time)

    # (after your loop and print statements)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Model Validation Report", fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    indices = list(range(len(l2_errors)))

    # 1. L2 error over samples
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(indices, l2_errors, color='steelblue', linewidth=0.8, alpha=0.7)
    ax1.axhline(mean_l2, color='red', linestyle='--', linewidth=1.5, label=f'Mean = {mean_l2:.4f}')
    ax1.set_title("L2 Error per Sample")
    ax1.set_xlabel("Sample index")
    ax1.set_ylabel("L2 Error")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. L∞ error over samples
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.plot(indices, linf_errors, color='darkorange', linewidth=0.8, alpha=0.7)
    ax2.axhline(mean_linf, color='red', linestyle='--', linewidth=1.5, label=f'Mean = {mean_linf:.4f}')
    ax2.axhline(max_linf, color='darkred', linestyle=':', linewidth=1.5, label=f'Max = {max_linf:.4f}')
    ax2.set_title("L∞ Error per Sample")
    ax2.set_xlabel("Sample index")
    ax2.set_ylabel("L∞ Error")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. L2 error histogram
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(l2_errors, bins=40, color='steelblue', edgecolor='white', linewidth=0.5)
    ax3.axvline(mean_l2, color='red', linestyle='--', linewidth=1.5, label=f'Mean')
    ax3.set_title("L2 Error Distribution")
    ax3.set_xlabel("L2 Error")
    ax3.set_ylabel("Count")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Prediction time histogram
    ax4 = fig.add_subplot(gs[1, 2])
    times_ms = [t * 1000 for t in prediction_times]
    ax4.hist(times_ms, bins=40, color='seagreen', edgecolor='white', linewidth=0.5)
    ax4.axvline(np.mean(times_ms), color='red', linestyle='--', linewidth=1.5,
                label=f'Mean = {np.mean(times_ms):.3f} ms')
    ax4.set_title("Prediction Time Distribution")
    ax4.set_xlabel("Time (ms)")
    ax4.set_ylabel("Count")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.savefig("validation_report.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Graph saved to validation_report.png")


if __name__ == "__main__":

    execAI()
