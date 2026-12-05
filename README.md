# Explainable Chest X-Ray Triage Assistant

An AI-based research prototype for multi-label chest X-ray classification and radiologist review.

## Features
- 14 thoracic finding predictions
- DenseNet-121 model
- ONNX Runtime inference
- Streamlit application
- Radiologist review queue
- Grad-CAM visualization example

## Run the Application
python -m streamlit run app/app.py

## Dataset
Uses a 10,000-image subset of NIH ChestX-ray14. Dataset files are not included.

## Disclaimer
This is an educational research prototype, not a medical diagnostic tool. Radiologist review is required.
