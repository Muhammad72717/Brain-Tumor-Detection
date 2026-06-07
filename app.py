import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(page_title="Brain Tumor Detection")

st.title("🧠 Brain Tumor Detection System")

# -----------------------------
# LOAD MODEL
# -----------------------------
model = load_model("brain_tumor_model.h5")

# IMPORTANT:
# CHANGE ORDER IF NEEDED
# Based on your dataset class_indices
#
# Example:
# {'yes': 0, 'no': 1}
#
# Then:
# labels = ['Tumor', 'No Tumor']
#
# If opposite:
# {'no': 0, 'yes': 1}
#
# Then:
# labels = ['No Tumor', 'Tumor']

labels = ['Tumor', 'No Tumor']

# -----------------------------
# IMAGE PREPROCESSING
# -----------------------------
def preprocess_image(image):
    image = image.resize((128, 128))
    image = image.convert("RGB")

    image = np.array(image)
    image = image / 255.0

    image = np.expand_dims(image, axis=0)

    return image

# -----------------------------
# FILE UPLOAD
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

# -----------------------------
# PREDICTION
# -----------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded MRI Image",
        use_container_width=True
    )

    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image)

    predicted_index = np.argmax(prediction)

    result = labels[predicted_index]

    confidence = float(np.max(prediction) * 100)

    # -----------------------------
    # DEBUG OUTPUT
    # -----------------------------
    st.write("Prediction Scores:", prediction)

    # -----------------------------
    # RESULTS
    # -----------------------------
    if confidence < 60:
        st.warning(
            f"⚠ Low Confidence Prediction: {result}"
        )
    else:
        st.success(f"Prediction: {result}")

    st.info(f"Confidence: {confidence:.2f}%")