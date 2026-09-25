import tensorflow as tf

from dataset_loader_v3 import test_ds

MODEL_PATH = (
    r"C:\BrainTumorProject\ai-model"
    r"\brain_tumor_efficientnetb0_v3.keras"
)

print("\n===== LOADING V3 MODEL =====")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

print("\n===== EVALUATING ON UNSEEN TEST SET =====")

test_loss, test_accuracy = model.evaluate(test_ds)

print("\n===== V3 TEST RESULTS =====")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")