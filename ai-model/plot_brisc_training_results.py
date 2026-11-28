
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("ai-model/brisc_unet_clean_results")
CSV = BASE / "training_history.csv"

df = pd.read_csv(CSV)
epochs = df["epoch"] + 1

# 1. Training and Validation Loss
plt.figure(figsize=(9, 5))
plt.plot(epochs, df["loss"], marker="o", label="Training Loss")
plt.plot(epochs, df["val_loss"], marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "training_validation_loss.png", dpi=300)
plt.close()

# 2. Training and Validation Dice
plt.figure(figsize=(9, 5))
plt.plot(epochs, df["dice_coefficient"], marker="o", label="Training Dice")
plt.plot(epochs, df["val_dice_coefficient"], marker="o", label="Validation Dice")
plt.xlabel("Epoch")
plt.ylabel("Dice Coefficient")
plt.title("Training and Validation Dice Coefficient")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "training_validation_dice.png", dpi=300)
plt.close()

# 3. Training and Validation IoU
plt.figure(figsize=(9, 5))
plt.plot(epochs, df["iou_score"], marker="o", label="Training IoU")
plt.plot(epochs, df["val_iou_score"], marker="o", label="Validation IoU")
plt.xlabel("Epoch")
plt.ylabel("IoU Score")
plt.title("Training and Validation IoU")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "training_validation_iou.png", dpi=300)
plt.close()

print("Successfully generated 3 training graphs.")

for name in [
    "training_validation_loss.png",
    "training_validation_dice.png",
    "training_validation_iou.png"
]:
    print(BASE / name)
