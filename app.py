
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# SAYFA AYARLARI
st.set_page_config(
    page_title="Mask Detection AI",
    page_icon="😷",
    layout="wide"
)

# MODELİ YÜKLE
@st.cache_resource
def load_mask_model():
    return tf.keras.models.load_model(
        "maskdetection.keras",
        compile=False
    )

model = load_mask_model()

# SINIF İSİMLERİ
class_names = [
    "incorrect_mask",
    
    "with_mask",
    "without_mask"
]

# BAŞLIK
st.title("😷 Mask Detection AI")
st.subheader("Face Mask Classification")

st.write(
    "Upload a face image to detect whether the person is wearing a mask."
)

# GÖRSEL YÜKLEME
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    # GÖRÜNTÜYÜ HAZIRLA
    img = image.resize((128, 128))

    img_array = np.array(img).astype("float32")
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # TAHMİN
    with st.spinner("Analyzing image..."):
        predictions = model.predict(
            img_array,
            verbose=0
        )[0]

    predicted_index = np.argmax(predictions)
    predicted_class = class_names[predicted_index]
    confidence = predictions[predicted_index] * 100

    with col2:
        st.subheader("Prediction")
        st.success(predicted_class)
        st.metric("Confidence", f"{confidence:.2f}%")

    # SINIF OLASILIKLARI
    st.subheader("Class Probabilities")

    for name, score in zip(class_names, predictions):
        st.write(f"**{name}**")
        st.progress(float(score))

else:
    st.info("Please upload an image to start.")
