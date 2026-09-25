import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models

# =========================
# MODEL CONFIGURATION
# =========================

INPUT_SHAPE = (224, 224, 3)
NUM_CLASSES = 4

# EfficientNetB0 pretrained model
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=INPUT_SHAPE
)

# =========================
# CONTROLLED FINE-TUNING
# =========================

# Freeze most layers
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Unfreeze last 20 layers
for layer in base_model.layers[-20:]:
    layer.trainable = True

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False


# =========================
# CLASSIFICATION HEAD
# =========================

model = models.Sequential([
    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.5),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# =========================
# COMPILE
# =========================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# =========================
# MODEL INFORMATION
# =========================

print("\n===== FINE-TUNING MODEL =====")

model.summary()

print("\n===== CONFIGURATION =====")
print("Base Model: EfficientNetB0")
print("Input Shape:", INPUT_SHAPE)
print("Classes:", NUM_CLASSES)
print("Last 20 layers: Trainable")
print("BatchNormalization: Frozen")
print("Learning Rate: 0.0001")
print("Dropout: 0.5")
print("Loss: Sparse Categorical Crossentropy")