import os
import re
import torch
import matplotlib.pyplot as plt

checkpoint_dir = "out"

files = [
    f for f in os.listdir(checkpoint_dir)
    if f.endswith(".pth") and "_epoch_" in f
]

# Sort by epoch number
files.sort(
    key=lambda x: int(re.search(r"_epoch_(\d+)\.pth", x).group(1))
)

epochs = []
train_losses = []
test_losses = []

for f in files:
    ckpt = torch.load(os.path.join(checkpoint_dir, f), map_location="cpu")

    epochs.append(ckpt["epoch"])
    train_losses.append(ckpt["train_loss"])
    test_losses.append(ckpt["test_loss"])

plt.figure(figsize=(10, 5))
plt.plot(epochs, train_losses, marker="o", label="Train Loss")
plt.plot(epochs, test_losses, marker="o", label="Test Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training History")
plt.grid(True)
plt.legend()
plt.show()
