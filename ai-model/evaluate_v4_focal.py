import tensorflow as tf
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix

from dataset_loader_v3 import test_ds


MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v4_focal.keras"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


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


print("\n===== LOADING V4 FOCAL MODEL =====")

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "loss_function": focal_loss(gamma=2.0)
    }
)

print("V4 model loaded successfully!")


print("\n===== GENERATING TEST PREDICTIONS =====")

y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_classes
    )


y_true = np.array(y_true)
y_pred = np.array(y_pred)


print("\n===== V4 CLASSIFICATION REPORT =====")

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print(report)


print("\n===== V4 CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_true,
    y_pred
)

print(cm)


print("\n===== CLASS NAMES =====")
print(CLASS_NAMES)