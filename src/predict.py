
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# CONFIGURATION

MODEL_PATH = "models/brain_mri_model_v3.keras"

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# LOAD MODEL

print("Loading NEUROVISION AI model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# PREDICTION FUNCTION

def predict_mri(image_path):

    if not os.path.isfile(image_path):
        print("Error: Image file not found.")
        return

    try:
        image = Image.open(image_path).convert("RGB")
        image = image.resize(IMG_SIZE)

        image_array = np.array(image)
        image_array = np.expand_dims(image_array, axis=0)

        # Preprocessing is already inside the model.
        predictions = model.predict(image_array, verbose=0)[0]

        predicted_index = np.argmax(predictions)
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = predictions[predicted_index] * 100

        print("\n" + "=" * 45)
        print("          NEUROVISION AI")
        print("       Brain MRI Analysis")
        print("=" * 45)

        print(f"\nPrediction: {predicted_class.upper()}")
        print(f"Confidence: {confidence:.2f}%")

        print("\nClass Probabilities")
        print("-" * 45)

        for class_name, probability in zip(CLASS_NAMES, predictions):
            print(f"{class_name:<12} {probability * 100:6.2f}%")

        print("\n" + "=" * 45)
        print("Educational/research use only.")
        print("Not a medical diagnosis.")
        print("=" * 45)

    except Exception as e:
        print(f"Error processing image: {e}")


# MAIN PROGRAM

if __name__ == "__main__":

    image_path = input(
        "\nEnter the path of the MRI image: "
    ).strip().strip('"')

    predict_mri(image_path)
