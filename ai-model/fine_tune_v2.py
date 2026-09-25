import tensorflow as tf

from dataset_loader_v2 import train_ds, val_ds
from model import model


# =========================
# FINE-TUNING CONFIGURATION
# =========================

EPOCHS = 5

MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_finetuned.keras"
)

print("\n===== STARTING FINE-TUNING =====")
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
# SAVE FINE-TUNED MODEL
# =========================

model.save(MODEL_PATH)

print("\n===== FINE-TUNING COMPLETED =====")
print("Model saved successfully!")
print("Saved to:", MODEL_PATH)