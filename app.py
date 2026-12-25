
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="🔢",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("digit_recognizer.keras")

model = load_model()

st.title("🔢 Handwritten Digit Recognizer")
st.write("Upload a handwritten digit image (0–9) and let AI recognize it!")

uploaded_file = st.file_uploader(
    "Upload your digit image",
    type=["png", "jpg", "jpeg"]
)

def preprocess_image(image):
    image = ImageOps.grayscale(image)

    # Invert light backgrounds to match MNIST
    corners = [
        image.getpixel((0, 0)),
        image.getpixel((image.width - 1, 0)),
        image.getpixel((0, image.height - 1)),
        image.getpixel((image.width - 1, image.height - 1))
    ]

    if np.mean(corners) > 127:
        image = ImageOps.invert(image)

    # Crop around the handwritten digit
    image = image.point(lambda p: 255 if p > 30 else 0)
    bbox = image.getbbox()

    if bbox:
        image = image.crop(bbox)

    # Resize while maintaining proportions
    image.thumbnail((20, 20))

    # Place digit in the center of a 28x28 image
    canvas = Image.new("L", (28, 28), 0)
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2
    canvas.paste(image, (x, y))

    return np.array(canvas, dtype="float32") / 255.0

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")
    st.image(image, width=200)

    processed = preprocess_image(image)

    prediction = model.predict(
        processed.reshape(1, 28, 28, 1),
        verbose=0
    )

    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100

    st.success(f"Predicted Digit: {digit}")

    st.metric("Prediction Confidence", f"{confidence:.2f}%")

    st.subheader("Prediction Probabilities")

    for i, probability in enumerate(prediction[0]):
        st.write(f"Digit {i}: {probability * 100:.2f}%")
        st.progress(float(probability))

else:
    st.info("Please upload an image containing a handwritten digit.")
