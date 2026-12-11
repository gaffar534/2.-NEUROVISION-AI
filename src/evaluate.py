
import os
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# CONFIGURATION
# ==========================================

TEST_DIR = "dataset/test"
MODEL_PATH = "models/brain_mri_model_v3.keras"
RESULTS_DIR = "results"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# LOAD TEST DATASET
# ==========================================

print("Loading test dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_dataset.class_names

print("Classes:", class_names)

# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")

# ==========================================
# GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    output_dict=True
)

print("\nCLASSIFICATION REPORT\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
)

# Save CSV
report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    os.path.join(RESULTS_DIR, "classification_report.csv")
)

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_true, y_pred)

print("\nCONFUSION MATRIX\n")
print(cm)

plt.figure(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    cmap="Blues",
    values_format="d",
    xticks_rotation=35,
    colorbar=False
)

plt.title(
    "NEUROVISION AI - Confusion Matrix",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# CLASS PERFORMANCE CHART
# ==========================================

metrics = ["precision", "recall", "f1-score"]

class_metrics = report_df.loc[
    class_names,
    metrics
]

ax = class_metrics.plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1.05),
    width=0.75
)

ax.set_title(
    "NEUROVISION AI - Class Performance",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("MRI Classification Category")
ax.set_ylabel("Score")

ax.set_xticklabels(
    class_names,
    rotation=15,
    ha="right"
)

ax.legend(
    title="Evaluation Metrics",
    loc="lower right"
)

ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "class_performance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# FINAL SUMMARY
# ==========================================

accuracy = np.mean(y_true == y_pred)

print("\n===================================")
print("NEUROVISION AI EVALUATION COMPLETE")
print("===================================")

print(f"Test Images: {len(y_true)}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nGenerated files:")

print("1. results/confusion_matrix.png")
print("2. results/class_performance.png")
print("3. results/classification_report.csv")
