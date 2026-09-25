import sys
from pathlib import Path
import tensorflow as tf

# Add ai-model folder to Python path
AI_MODEL_DIR = Path(__file__).resolve().parent
sys.path.append(str(AI_MODEL_DIR))

# Load dataset and model
from dataset_loader import train_ds, test_ds
from model import model

print("Training pipeline connected successfully!")

print(
    "Training batches:",
    tf.data.experimental.cardinality(train_ds).numpy()
)

print(
    "Testing batches:",
    tf.data.experimental.cardinality(test_ds).numpy()
)

print("Model ready for training!")

# --------------------------------------------------
# Training
# --------------------------------------------------

EPOCHS = 5

print(f"Starting training for {EPOCHS} epochs...")

history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS
)

print("Training completed successfully!")

MODEL_PATH = AI_MODEL_DIR / "brain_tumor_efficientnetb0.keras"

model.save(MODEL_PATH)

print(f"Model saved successfully to: {MODEL_PATH}")