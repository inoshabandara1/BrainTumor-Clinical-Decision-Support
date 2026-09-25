import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path


MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v4_focal.keras"
)

IMAGE_DIR = Path(
    r"C:\BrainTumorProject\ai-model"
    r"\misclassified_v3\meningioma_as_glioma"
)

OUTPUT_DIR = Path(
    r"C:\BrainTumorProject\ai-model"
    r"\gradcam_v4_results"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_SIZE = (224, 224)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# FOCAL LOSS
# =========================================================

def focal_loss(gamma=2.0):

    def loss_function(y_true, y_pred):

        y_true = tf.cast(
            y_true,
            tf.int32
        )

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

        loss = (
            focal_weight *
            cross_entropy
        )

        return tf.reduce_sum(
            loss,
            axis=-1
        )

    return loss_function


print("\n===== LOADING V4 MODEL =====")

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "loss_function": focal_loss(gamma=2.0)
    }
)

print("V4 model loaded successfully!")


# =========================================================
# FIND LAST CONVOLUTIONAL LAYER
# =========================================================

base_model = model.layers[0]

last_conv_layer = None

for layer in reversed(base_model.layers):

    if isinstance(
        layer,
        tf.keras.layers.Conv2D
    ):
        last_conv_layer = layer
        break


if last_conv_layer is None:

    raise ValueError(
        "Could not find Conv2D layer."
    )


print(
    "Grad-CAM layer:",
    last_conv_layer.name
)


# =========================================================
# GRAD-CAM FUNCTION
# =========================================================

def make_gradcam(image_array):

    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, base_output = (
            grad_model(image_array)
        )

        x = model.layers[1](
            base_output
        )

        x = model.layers[2](x)

        x = model.layers[3](x)

        predictions = model.layers[4](x)

        predicted_class = tf.argmax(
            predictions[0]
        )

        class_score = predictions[
            :,
            predicted_class
        ]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = (
        conv_outputs @
        pooled_gradients[..., tf.newaxis]
    )

    heatmap = tf.squeeze(
        heatmap
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    max_value = tf.reduce_max(
        heatmap
    )

    if max_value > 0:

        heatmap /= max_value

    return (
        heatmap.numpy(),
        int(
            predicted_class.numpy()
        ),
        predictions.numpy()[0]
    )


# =========================================================
# SELECT 5 IMAGES
# =========================================================

print(
    "\n===== FINDING 5 MISCLASSIFIED IMAGES ====="
)

images = sorted(
    IMAGE_DIR.glob("*")
)

if len(images) == 0:

    raise FileNotFoundError(
        "No images found in: " +
        str(IMAGE_DIR)
    )


selected_images = images[:5]

print(
    "Images selected:",
    len(selected_images)
)


# =========================================================
# PROCESS IMAGES
# =========================================================

for index, image_path in enumerate(
    selected_images,
    start=1
):

    print(
        f"\n===== IMAGE {index}/5 ====="
    )

    print(
        "Image:",
        image_path.name
    )

    original = cv2.imread(
        str(image_path)
    )

    if original is None:

        print(
            "Could not load image."
        )

        continue


    original_rgb = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )


    resized = cv2.resize(
        original_rgb,
        IMAGE_SIZE
    )


    image_array = resized.astype(
        np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )


    heatmap, predicted_class, probabilities = (
        make_gradcam(
            image_array
        )
    )


    predicted_name = (
        CLASS_NAMES[
            predicted_class
        ]
    )


    print(
        "Prediction:",
        predicted_name
    )


    print(
        "Probabilities:"
    )


    for class_name, probability in zip(
        CLASS_NAMES,
        probabilities
    ):

        print(
            f"  {class_name}: "
            f"{probability * 100:.2f}%"
        )


    # Convert heatmap
    heatmap_uint8 = np.uint8(
        255 * heatmap
    )


    heatmap_resized = cv2.resize(
        heatmap_uint8,
        (
            original.shape[1],
            original.shape[0]
        )
    )


    heatmap_color = cv2.applyColorMap(
        heatmap_resized,
        cv2.COLORMAP_JET
    )


    # Overlay
    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap_color,
        0.4,
        0
    )


    output_path = (
        OUTPUT_DIR /
        f"gradcam_{image_path.stem}.jpg"
    )


    cv2.imwrite(
        str(output_path),
        overlay
    )


    print(
        "Saved:",
        output_path
    )


print(
    "\n===== V4 GRAD-CAM COMPLETED ====="
)

print(
    "Results folder:"
)

print(
    OUTPUT_DIR
)