
import streamlit as st
from PIL import Image
from pathlib import Path
from datetime import datetime
import csv
import sys
import uuid

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_prediction import predict

# File storage
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "review_images"
QUEUE_FILE = DATA_DIR / "review_queue.csv"

DATA_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

# Review queue columns
QUEUE_FIELDS = [
    "Case_ID",
    "Image_Name",
    "Predicted_Disease",
    "Probability",
    "Review_Status",
    "Date_Time",
    "Image_Path"
]


def create_queue_file():
    if not QUEUE_FILE.exists():
        with open(QUEUE_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=QUEUE_FIELDS)
            writer.writeheader()


def read_review_queue():
    create_queue_file()

    with open(QUEUE_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader)


def save_review_case(image_name, disease, probability, image_bytes):
    create_queue_file()

    case_id = str(uuid.uuid4())[:8]
    image_path = IMAGE_DIR / f"{case_id}_{image_name}"

    with open(image_path, "wb") as file:
        file.write(image_bytes)

    case = {
        "Case_ID": case_id,
        "Image_Name": image_name,
        "Predicted_Disease": disease,
        "Probability": f"{probability:.4f}",
        "Review_Status": "Pending",
        "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Image_Path": str(image_path)
    }

    with open(QUEUE_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=QUEUE_FIELDS)
        writer.writerow(case)


def update_review_status(case_id, new_status):
    rows = read_review_queue()

    for row in rows:
        if row["Case_ID"] == case_id:
            row["Review_Status"] = new_status

    with open(QUEUE_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=QUEUE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# Streamlit page
st.set_page_config(
    page_title="Explainable Chest X-Ray Triage Assistant",
    page_icon="🩻",
    layout="wide"
)

st.title("🩻 Explainable Chest X-Ray Triage Assistant")

st.write(
    "Upload a chest X-ray image to explore AI-generated predictions "
    "and radiologist review cases."
)

st.warning(
    "Research prototype only. This application does not provide "
    "a medical diagnosis. Radiologist review is required."
)

# Image upload
uploaded_file = st.file_uploader(
    "Upload Chest X-Ray Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Chest X-Ray",
        use_container_width=True
    )

    if st.button("Analyze X-Ray"):

        with st.spinner("Analyzing X-ray image..."):
            results = predict(image)

        st.session_state["results"] = results
        st.session_state["image_bytes"] = image_bytes
        st.session_state["image_name"] = uploaded_file.name
        st.session_state["saved"] = False

    # Display predictions
    if "results" in st.session_state:

        st.subheader("AI Prediction Results")

        flagged_results = []

        for result in st.session_state["results"]:

            disease = result["disease"]
            probability = result["probability"]
            flagged = result["flagged"]

            st.write(f"**{disease}** — {probability * 100:.2f}%")
            st.progress(float(probability))

            if flagged:
                st.warning("Flagged for radiologist review")
                flagged_results.append(result)

        # Save flagged cases
        if flagged_results:

            if st.button("Save Flagged Cases"):

                if not st.session_state.get("saved", False):

                    for result in flagged_results:
                        save_review_case(
                            st.session_state["image_name"],
                            result["disease"],
                            result["probability"],
                            st.session_state["image_bytes"]
                        )

                    st.session_state["saved"] = True
                    st.success(
                        f"{len(flagged_results)} flagged cases saved!"
                    )

                else:
                    st.info("These cases have already been saved.")

        else:
            st.info("No findings crossed the review thresholds.")

# Radiologist review queue
st.divider()
st.header("📋 Radiologist Review Queue")

try:
    review_rows = read_review_queue()

    if review_rows:

        pending_count = sum(
            row["Review_Status"] == "Pending"
            for row in review_rows
        )

        reviewed_count = sum(
            row["Review_Status"] == "Reviewed"
            for row in review_rows
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Cases", len(review_rows))
        col2.metric("Pending Cases", pending_count)
        col3.metric("Reviewed Cases", reviewed_count)

        st.subheader("Review Cases")

        for row in review_rows:

            with st.expander(
                f'{row["Predicted_Disease"]} | Case {row["Case_ID"]}'
            ):

                st.write("Image:", row["Image_Name"])
                st.write(
                    "Prediction probability:",
                    f'{float(row["Probability"]) * 100:.2f}%'
                )
                st.write("Date:", row["Date_Time"])

                image_path = Path(row["Image_Path"])

                if image_path.exists():
                    st.image(
                        str(image_path),
                        caption="Case X-Ray",
                        width=300
                    )

                st.write("Current status:", row["Review_Status"])

                new_status = st.selectbox(
                    "Update review status",
                    ["Pending", "Reviewed"],
                    index=(
                        0 if row["Review_Status"] == "Pending" else 1
                    ),
                    key=f'status_{row["Case_ID"]}'
                )

                if st.button(
                    "Update Status",
                    key=f'update_{row["Case_ID"]}'
                ):
                    update_review_status(
                        row["Case_ID"],
                        new_status
                    )
                    st.success("Review status updated!")
                    st.rerun()

    else:
        st.info("No cases available for review yet.")

except Exception as e:
    st.error(f"Unable to read review queue: {e}")

# Grad-CAM Explainability Example
st.divider()
st.header("🔍 Grad-CAM Explainability")

st.write(
    "This is a Grad-CAM example for the test X-ray "
"image 00008234_000.png. The predicted finding is Nodule."
)

gradcam_path = PROJECT_ROOT / "GradCAM_Results" / "nodule_gradcam_00008234.png"
if gradcam_path.exists():
    st.image(
        str(gradcam_path),
        caption="Grad-CAM example: Nodule — 00008234_000.png",
        width="stretch"
    )
else:
    st.warning("Grad-CAM image not found.")
