import tensorflow as tf

from dataset_loader_v2 import train_ds, val_ds
from model import model


# =========================
# TRAINING CONFIGURATION
# =========================

EPOCHS = 5

print("\n===== STARTING MODEL TRAINING =====")
print("Epochs:", EPOCHS)
print("Training dataset: 5040 images")
print("Validation dataset: 560 images")
print("Test dataset: NOT USED during training")


# =========================
# TRAIN MODEL
# =========================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)


# =========================
# SAVE MODEL
# =========================

MODEL_PATH = r"C:\BrainTumorProject\ai-model\brain_tumor_efficientnetb0_v2.keras"

model.save(MODEL_PATH)

print("\n===== TRAINING COMPLETED =====")
print("Model saved successfully!")
print("Saved to:", MODEL_PATH)