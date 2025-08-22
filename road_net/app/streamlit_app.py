import streamlit as st
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Road Net - Traffic Condition Classifier", layout="centered")

@st.cache_resource
def load_model(path: str):
    return tf.keras.models.load_model(path)

def preprocess(img: Image.Image, size=(64, 64)):
    img = img.convert("RGB").resize(size)
    arr = (np.array(img) / 255.0).astype("float32")
    return arr

st.title("🚦 Road Net")
st.write("Upload a road image and classify the traffic condition.")

model_path = st.sidebar.text_input("Model path (.keras or SavedModel dir)", value="outputs/best_model.keras")
img_size = st.sidebar.text_input("Image size (H,W)", value="64,64")
img_h, img_w = map(int, img_size.split(","))

if model_path:
    try:
        model = load_model(model_path)
        st.sidebar.success("Model loaded.")
    except Exception as e:
        st.sidebar.error(f"Failed to load model: {e}")
        st.stop()
else:
    st.info("Provide a model path.")
    st.stop()

uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded)
    st.image(image, caption="Input", use_column_width=True)
    arr = preprocess(image, (img_h, img_w))
    preds = model.predict(arr[None, ...])[0]
    top = int(np.argmax(preds))
    conf = float(preds[top])

    # Try model.class_names if attached, else index labels
    class_names = getattr(model, "class_names", None)
    label = class_names[top] if class_names else str(top)

    st.subheader("Prediction")
    st.metric(label=label, value=f"{conf:.2%}")
