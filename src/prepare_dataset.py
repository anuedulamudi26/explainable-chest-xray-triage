
import csv
import os

# 1. Define dataset paths
CSV_PATH = "Dataset/Data_Entry_2017_v2020.csv"
IMAGE_DIR = "Dataset/images"

# 2. Store image information
dataset = []

# 3. Read the CSV file
with open(CSV_PATH, "r", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        image_name = row["Image Index"]
        labels = row["Finding Labels"].split("|")

        image_path = os.path.join(IMAGE_DIR, image_name)

        # 4. Check whether image exists
        if os.path.exists(image_path):

            dataset.append({
                "image": image_path,
                "labels": labels,
                "patient_id": row["Patient ID"]
            })

# 5. Display results
print("Dataset preparation completed!")
print("Total matched images:", len(dataset))

print("\nFirst 5 records:")

for item in dataset[:5]:
    print(item)
