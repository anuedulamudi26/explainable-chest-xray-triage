
from PIL import Image
import os

IMAGE_DIR = "Dataset/images"
OUTPUT_DIR = "Dataset/processed_images"

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 100

image_files = os.listdir(IMAGE_DIR)

total_processed = 0
total_errors = 0

while True:

    pending_files = [
        name for name in image_files
        if not os.path.exists(os.path.join(OUTPUT_DIR, name))
    ]

    if not pending_files:
        break

    batch = pending_files[:BATCH_SIZE]

    for image_name in batch:

        input_path = os.path.join(IMAGE_DIR, image_name)
        output_path = os.path.join(OUTPUT_DIR, image_name)

        try:
            with Image.open(input_path) as image:
                image = image.convert("RGB")
                image = image.resize(IMAGE_SIZE)
                image.save(output_path, format="PNG")

            total_processed += 1

        except Exception as error:
            total_errors += 1
            print("Error:", image_name, error)

    print("New images processed:", total_processed)
    print("Images remaining:", len(pending_files) - len(batch))

print("\nPREPROCESSING COMPLETED!")
print("New images processed:", total_processed)
print("Total images available:", len(os.listdir(OUTPUT_DIR)))
print("Errors:", total_errors)
                                                