import tensorflow as tf

from dataset_loader_v3 import train_ds, val_ds
from model_v3 import model


# =========================
# TRAINING CONFIGURATION
# =========================

EPOCHS = 5

MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v3.keras"
)


print("\n===== STARTING V3 TRAINING =====")
print("Epochs:", EPOCHS)
print("Training images: 5040")
print("Validation images: 560")
print("Test images: NOT USED")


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

model.save(MODEL_PATH)


print("\n===== V3 TRAINING COMPLETED =====")
print("Model saved successfully!")
print("Saved to:", MODEL_PATH)