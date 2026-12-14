"""
Model Evaluation
Stroke Detection Project
"""

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from dataset import load_datasets

from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess


# ============================================================
# SELECT MODEL
# ============================================================

MODEL_NAME = "EfficientNetB0"

MODEL_PATHS = {
    "CNN": "models/cnn.keras",
    "MobileNetV2": "models/mobilenetv2.keras",
    "ResNet50": "models/resnet50.keras",
    "EfficientNetB0": "models/stroke_detection_model.keras",
    "DenseNet121": "models/densenet121.keras"
}


# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = MODEL_PATHS[MODEL_NAME]

print("=" * 60)
print(f"Evaluating {MODEL_NAME}")
print("=" * 60)

# ============================================================
# LOAD MODEL
# ============================================================

if MODEL_NAME == "EfficientNetB0":

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": efficientnet_preprocess
        },
        compile=False
    )

elif MODEL_NAME == "MobileNetV2":

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": mobilenet_preprocess
        },
        compile=False
    )

elif MODEL_NAME == "ResNet50":

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": resnet_preprocess
        },
        compile=False
    )

elif MODEL_NAME == "DenseNet121":

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": densenet_preprocess
        },
        compile=False
    )

else:

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ============================================================
# LOAD DATASET
# ============================================================

_, _, test_dataset, class_names = load_datasets()

print("\nClasses:", class_names)
print("Test File Count:", len(test_dataset.file_paths))


# ============================================================
# MODEL-SPECIFIC PREPROCESSING
# ============================================================

if MODEL_NAME == "CNN":

    # CNN already contains:
    # layers.Rescaling(1./255)
    print("Using CNN internal Rescaling(1./255)")

elif MODEL_NAME == "MobileNetV2":

    print("Using MobileNetV2 preprocess_input")

    test_dataset = test_dataset.map(
        lambda x, y: (
            mobilenet_preprocess(tf.cast(x, tf.float32)),
            y
        )
    )

elif MODEL_NAME == "ResNet50":

    print("Using ResNet50 preprocess_input")

    test_dataset = test_dataset.map(
        lambda x, y: (
            resnet_preprocess(tf.cast(x, tf.float32)),
            y
        )
    )

elif MODEL_NAME == "EfficientNetB0":

    print("Using EfficientNetB0 preprocess_input")

    test_dataset = test_dataset.map(
        lambda x, y: (
            efficientnet_preprocess(tf.cast(x, tf.float32)),
            y
        )
    )

elif MODEL_NAME == "DenseNet121":

    print("Using DenseNet121 preprocess_input")

    test_dataset = test_dataset.map(
        lambda x, y: (
            densenet_preprocess(tf.cast(x, tf.float32)),
            y
        )
    )


# ============================================================
# PREDICTION
# ============================================================

print("\nPredicting Test Dataset...")

y_pred_prob = model.predict(test_dataset)

y_pred = np.argmax(y_pred_prob, axis=1)


# ============================================================
# TRUE LABELS
# ============================================================

y_true = np.concatenate([
    np.argmax(labels.numpy(), axis=1)
    for images, labels in test_dataset
])


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)


TN, FP, FN, TP = cm.ravel()

print("\nTN =", TN)
print("FP =", FP)
print("FN =", FN)
print("TP =", TP)


# ============================================================
# METRICS
# ============================================================

accuracy = (TP + TN) / (TP + TN + FP + FN)

precision = TP / (TP + FP) if (TP + FP) != 0 else 0

recall = TP / (TP + FN) if (TP + FN) != 0 else 0

specificity = TN / (TN + FP) if (TN + FP) != 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) != 0
    else 0
)


# ============================================================
# ROC-AUC
# ============================================================

y_score = y_pred_prob[:, 1]

fpr, tpr, thresholds = roc_curve(
    y_true,
    y_score
)

roc_auc = auc(fpr, tpr)


# ============================================================
# FINAL METRICS
# ============================================================

print("\n" + "=" * 60)
print(f"FINAL EVALUATION METRICS - {MODEL_NAME}")
print("=" * 60)

print(f"Accuracy    : {accuracy * 100:.2f}%")
print(f"Precision   : {precision * 100:.2f}%")
print(f"Recall      : {recall * 100:.2f}%")
print(f"Specificity : {specificity * 100:.2f}%")
print(f"F1-Score    : {f1 * 100:.2f}%")
print(f"ROC-AUC     : {roc_auc:.4f}")

print("=" * 60)