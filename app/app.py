import os
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

# 1. Page configuration
st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐾",
    layout="centered"
)

# 2. Consistent settings & paths
IMG_SIZE = (224, 224)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cat_dog_mobilenetv2.keras")
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

# 3. Load the trained model once and cache it in memory
@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_trained_model()

# 4. Sidebar with project information
with st.sidebar:
    st.header("About This Project")
    st.write("**Title:** Cat vs Dog Image Classification")
    st.write("**Model:** Transfer Learning (MobileNetV2)")
    st.write("**Input Size:** 224 x 224 RGB")
    st.write("**Classes:** Cat (0), Dog (1)")
    st.info("Upload any clear photo of a cat or dog in JPG, JPEG, PNG, or WEBP format.")

# 5. Main page header
st.title("Cat vs Dog Image Classifier")
st.write("Upload a photo of a **Cat** or **Dog** below, and the Machine Learning model will predict what it is!")

# 6. File uploader widget
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png", "webp"]
)

# 7. Run preprocessing & prediction when an image is uploaded
if uploaded_file is not None:
    with Image.open(uploaded_file) as img:
        img = ImageOps.exif_transpose(img)
        img_rgb = img.convert("RGB")
        img_resized = img_rgb.resize(IMG_SIZE)

    # Preprocess for MobileNetV2
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)

    # Predict
    with st.spinner("Analyzing image..."):
        dog_prob = float(model.predict(img_preprocessed, verbose=0)[0][0])
        cat_prob = 1.0 - dog_prob

    if dog_prob >= 0.5:
        label = "DOG"
        confidence = dog_prob * 100
    else:
        label = "CAT"
        confidence = cat_prob * 100

    # 8. Display uploaded image and prediction side by side
    col1, col2 = st.columns(2)

    with col1:
        st.image(img_rgb, caption="Uploaded Image", width="stretch")

    with col2:
        st.subheader("Prediction Result")
        st.success(f"**Predicted Class:** {label}")
        st.metric(label="Confidence", value=f"{confidence:.2f}%")

        st.write("**Class Probabilities:**")
        st.write(f"Cat: {cat_prob * 100:.2f}%")
        st.progress(float(cat_prob))
        st.write(f"Dog: {dog_prob * 100:.2f}%")
        st.progress(float(dog_prob))

        if confidence < 70:
            st.warning("Low confidence: the photo may be blurry or not clearly a cat/dog.")
