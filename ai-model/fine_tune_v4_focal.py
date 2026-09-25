import tensorflow as tf

from dataset_loader_v3 import train_ds, val_ds

BASE_MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v3_finetuned.keras"
)

OUTPUT_MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v4_focal.keras"
)

print("\n===== LOADING V3 FINE-TUNED MODEL =====")

model = tf.keras.models.load_model(BASE_MODEL_PATH)

print("V3 fine-tuned model loaded successfully!")

base_model = model.layers[0]

# Fine-tune last 20 layers
base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

for layer in base_model.layers[-20:]:
    layer.trainable = True

# Keep Batch Normalization frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False


# Focal Loss
def focal_loss(gamma=2.0):

    def loss_function(y_true, y_pred):

        y_true = tf.cast(y_true, tf.int32)

        y_true_one_hot = tf.one_hot(
            y_true,
            depth=4
        )

        y_pred = tf.clip_by_value(
            y_pred,
            1e-7,
            1.0 - 1e-7
        )

        cross_entropy = (
            -y_true_one_hot *
            tf.math.log(y_pred)
        )

        focal_weight = tf.pow(
            1.0 - y_pred,
            gamma
        )

        loss = focal_weight * cross_entropy

        return tf.reduce_sum(
            loss,
            axis=-1
        )

    return loss_function


print("\n===== V4 FOCAL LOSS CONFIGURATION =====")

print("Base Model: EfficientNetB0")
print("Trainable Layers: Last 20")
print("BatchNormalization: Frozen")
print("Learning Rate: 0.00005")
print("Loss: Focal Loss")
print("Gamma: 2.0")
print("Epochs: 5")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00005
    ),
    loss=focal_loss(gamma=2.0),
    metrics=["accuracy"]
)

print("\n===== STARTING V4 TRAINING =====")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

model.save(OUTPUT_MODEL_PATH)

print("\n===== V4 TRAINING COMPLETED =====")
print("V4 model saved successfully!")
print("Saved to:", OUTPUT_MODEL_PATH)