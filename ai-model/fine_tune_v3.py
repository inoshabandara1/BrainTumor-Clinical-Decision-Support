import tensorflow as tf

from dataset_loader_v3 import train_ds, val_ds

BASE_MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v3.keras"
)

OUTPUT_MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v3_finetuned.keras"
)

print("\n===== LOADING V3 MODEL =====")

model = tf.keras.models.load_model(BASE_MODEL_PATH)

print("V3 model loaded successfully!")

# Find EfficientNetB0 base model
base_model = model.layers[0]

print("\n===== FINE-TUNING CONFIGURATION =====")

# Freeze all layers first
base_model.trainable = True

# Freeze all except last 20 layers
for layer in base_model.layers[:-20]:
    layer.trainable = False

for layer in base_model.layers[-20:]:
    layer.trainable = True

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("Base Model: EfficientNetB0")
print("Trainable Layers: Last 20")
print("BatchNormalization: Frozen")
print("Learning Rate: 0.0001")
print("Epochs: 5")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n===== TRAINABLE STATUS =====")

trainable_count = sum(
    1 for layer in base_model.layers
    if layer.trainable
)

print("Trainable base-model layers:", trainable_count)

print("\n===== STARTING V3 FINE-TUNING =====")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

model.save(OUTPUT_MODEL_PATH)

print("\n===== V3 FINE-TUNING COMPLETED =====")
print("Fine-tuned model saved successfully!")
print("Saved to:", OUTPUT_MODEL_PATH)