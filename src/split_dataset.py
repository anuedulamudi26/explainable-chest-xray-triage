
import csv
import os
import random
import shutil
from collections import defaultdict

CSV_PATH = "Dataset/Data_Entry_2017_v2020.csv"
IMAGE_DIR = "Dataset/processed_images"
OUTPUT_DIR = "Dataset/split"

random.seed(42)

# Group images by patient
patients = defaultdict(list)

with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image_name = row["Image Index"]
        patient_id = row["Patient ID"]
        image_path = os.path.join(IMAGE_DIR, image_name)

        if os.path.exists(image_path):
            patients[patient_id].append(image_name)

# Shuffle patient IDs
patient_ids = list(patients.keys())
random.shuffle(patient_ids)

# Split patients into three groups
total = len(patient_ids)
train_end = int(total * 0.8)
val_end = int(total * 0.9)

train_patients = patient_ids[:train_end]
val_patients = patient_ids[train_end:val_end]
test_patients = patient_ids[val_end:]

splits = {
    "train": train_patients,
    "validation": val_patients,
    "test": test_patients
}

# Copy images into split folders
for split_name, ids in splits.items():
    split_dir = os.path.join(OUTPUT_DIR, split_name, "images")
    os.makedirs(split_dir, exist_ok=True)

    for patient_id in ids:
        for image_name in patients[patient_id]:
            source = os.path.join(IMAGE_DIR, image_name)
            destination = os.path.join(split_dir, image_name)
            shutil.copy2(source, destination)

    print(split_name, "patients:", len(ids))

print("\nDataset splitting completed!")
print("Training images:", sum(len(patients[p]) for p in train_patients))
print("Validation images:", sum(len(patients[p]) for p in val_patients))
print("Testing images:", sum(len(patients[p]) for p in test_patients))
