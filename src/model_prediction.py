
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


# Model file location
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "densenet121_epoch3.onnx"
)

# 14 disease classes in the same order used during training
DISEASE_NAMES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax"
]

# Validation-selected experimental thresholds
THRESHOLDS = np.array([
    0.26, 0.05, 0.16, 0.08,
    0.16, 0.06, 0.05, 0.05,
    0.24, 0.23, 0.07, 0.05,
    0.05, 0.12
], dtype=np.float32)


# Load ONNX model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)


def preprocess_image(image):
    """Prepare an X-ray image for model prediction."""

    image = image.convert("RGB")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)

    image_array = np.asarray(image, dtype=np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image_array = (image_array - mean) / std

    # HWC to CHW and add batch dimension
    image_array = np.transpose(image_array, (2, 0, 1))
    image_array = np.expand_dims(image_array, axis=0)

    return image_array.astype(np.float32)


def predict(image):
    """Generate experimental disease prediction scores."""

    input_data = preprocess_image(image)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    logits = session.run(
        [output_name],
        {input_name: input_data}
    )[0]

    # Convert logits into probabilities
    probabilities = 1.0 / (1.0 + np.exp(-logits[0]))

    results = []

    for index, disease in enumerate(DISEASE_NAMES):
        results.append({
            "disease": disease,
            "probability": float(probabilities[index]),
            "flagged": bool(
                probabilities[index] >= THRESHOLDS[index]
            )
        })

    results.sort(
        key=lambda item: item["probability"],
        reverse=True
    )

    return results
