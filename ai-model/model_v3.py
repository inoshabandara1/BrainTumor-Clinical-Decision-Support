import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models


# =========================
# MODEL CONFIGURATION
# =========================

INPUT_SHAPE = (224, 224, 3)
NUM_CLASSES = 4


# =========================
# EFFICIENTNETB0
# =========================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=INPUT_SHAPE
)


# Initially freeze pretrained model
base_model.trainable = False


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
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# =========================
# MODEL INFORMATION
# =========================

print("\n===== V3 MODEL =====")

model.summary()

print("\n===== V3 CONFIGURATION =====")
print("Base Model: EfficientNetB0")
print("Input Shape:", INPUT_SHAPE)
print("Classes:", NUM_CLASSES)
print("Dropout: 0.5")
print("Learning Rate: 0.001")
print("Loss: Sparse Categorical Crossentropy")
print("Base Model Frozen: True")