import tensorflow as tf
import numpy as np
from pathlib import Path

ROOT = Path(r"C:\BrainTumorProject")

KERAS_PATH = ROOT / "ai-model" / "brain_tumor_efficientnetb0_v4_focal.keras"
TFLITE_PATH = ROOT / "mobile_app" / "assets" / "models" / "brain_tumor_efficientnetb0_v4_focal.tflite"
TEST_DIR = ROOT / "dataset" / "Brain Tumor MRI Dataset" / "Testing"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

print("\nLoading Keras model...")
keras_model = tf.keras.models.load_model(
    KERAS_PATH, compile=False
)

print("Loading TFLite model...")
interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

for class_name in CLASSES:
    folder = TEST_DIR / class_name
    images = [
        p for p in folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    if not images:
        print("No image found:", class_name)
        continue

    image_path = images[0]

    # Same TensorFlow preprocessing for both models
    image = tf.io.read_file(str(image_path))
    image = tf.image.decode_image(
        image, channels=3, expand_animations=False
    )
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)
    input_data = tf.expand_dims(image, axis=0).numpy()

    # Keras prediction
    keras_output = keras_model.predict(input_data, verbose=0)[0]

    # TFLite prediction using exactly the same input
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    tflite_output = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    keras_class = CLASSES[int(np.argmax(keras_output))]
    tflite_class = CLASSES[int(np.argmax(tflite_output))]

    difference = np.max(np.abs(keras_output - tflite_output))

    print("\n--------------------------------")
    print("Actual class:", class_name)
    print("Keras prediction:", keras_class)
    print("TFLite prediction:", tflite_class)
    print("Keras probabilities:", np.round(keras_output, 5))
    print("TFLite probabilities:", np.round(tflite_output, 5))
    print("Maximum difference:", difference)
    print("Prediction match:", keras_class == tflite_class)

print("\nComparison completed.")
