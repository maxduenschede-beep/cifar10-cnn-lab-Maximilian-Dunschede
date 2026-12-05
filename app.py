import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

st.set_page_config(page_title="CIFAR-10 Image Classifier", page_icon="🖼️")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cifar10_model.keras", compile=False)


model = load_model()

st.title("CIFAR-10 Image Classifier")
st.write(
    "Upload a photo of an **airplane, automobile, bird, cat, deer, dog, frog, "
    "horse, ship or truck**. My convolutional neural network "
    "(**91.3% test accuracy**) will guess what it shows."
)
st.caption("Tip: photos with one clear object in the middle work best.")

file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Your image", use_container_width=True)

    # Same preparation as in training: 32 x 32 pixels, values from 0 to 1
    small = img.resize((32, 32))
    x = np.array(small, dtype="float32") / 255.0
    x = np.expand_dims(x, 0)

    probs = model.predict(x, verbose=0)[0].astype("float32")
    order = np.argsort(probs)[::-1]

    with col2:
        st.image(small.resize((160, 160), Image.NEAREST),
                 caption="What the model sees (32 x 32 pixels)")
        st.subheader(f"Prediction: {CLASSES[order[0]]}")
        st.metric("Confidence", f"{probs[order[0]] * 100:.1f}%")
        st.write("Next guesses: "
                 + ", ".join(f"{CLASSES[i]} ({probs[i] * 100:.1f}%)"
                             for i in order[1:3]))

    st.write("Probability for each class:")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=CLASSES))
