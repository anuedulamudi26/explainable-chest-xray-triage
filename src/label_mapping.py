
import csv
import os

DISEASES = [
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

# Create disease-to-index mapping
label_to_index = {
    label: index for index, label in enumerate(DISEASES)
}

def encode_labels(labels):
    vector = [0] * len(DISEASES)

    for label in labels:
        if label in label_to_index:
            vector[label_to_index[label]] = 1

    return vector


# Read original dataset CSV
records = {}

with open(
    "Dataset/Data_Entry_2017_v2020.csv",
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        image_name = row["Image Index"]
        patient_id = row["Patient ID"]
        labels = row["Finding Labels"].split("|")

        records[image_name] = {
            "patient_id": patient_id,
            "labels": encode_labels(labels)
        }


# Connect labels to train, validation and test images
splits = ["train", "validation", "test"]

for split_name in splits:

    image_dir = os.path.join(
        "Dataset", "split", split_name, "images"
    )

    output_file = os.path.join(
        "Dataset", "split", split_name, "labels.csv"
    )

    image_count = 0

    with open(output_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Image", "Patient_ID"] + DISEASES
        )

        for image_name in os.listdir(image_dir):

            if image_name not in records:
                continue

            image_path = os.path.join(image_dir, image_name)

            patient_id = records[image_name]["patient_id"]
            labels = records[image_name]["labels"]

            writer.writerow(
                [image_path, patient_id] + labels
            )

            image_count += 1

    print(split_name, "labels created:", image_count)

print("\nLABEL MAPPING COMPLETED!")
print("Total disease labels:", len(DISEASES))
