import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import json
import os

from streamlit_paste_button import paste_image_button

# Page Config
st.set_page_config(
    page_title="RecycleVision",
    page_icon="♻️",
    layout="centered"
)

# Custom CSS for aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        height: 50px;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
        border-left: 5px solid #4CAF50;
    }
    h1 {
        color: #2E7D32;
    }
    </style>
""", unsafe_allow_html=True)

# Title and Header
st.title("♻️ RecycleVision")
st.markdown("### AI-Powered Waste Classification System")
st.markdown("Upload or paste an image of waste (plastic, glass, paper, etc.) and let AI identify it.")

# Load Model & Labels
@st.cache_resource
def load_model_and_labels():
    model_path = 'models/best_model_optimized.keras'
    labels_path = 'models/class_indices.json'
    
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please train the model first.")
        return None, None
    
    if not os.path.exists(labels_path):
        st.error(f"Labels not found at {labels_path}.")
        return None, None
        
    try:
        model = tf.keras.models.load_model(model_path)
        with open(labels_path, 'r') as f:
            class_indices = json.load(f)
        # Invert mapping: {"class": 0} -> {0: "class"}
        labels = {v: k for k, v in class_indices.items()}
        return model, labels
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

model, labels = load_model_and_labels()

# Prediction Logic
def predict_image(image, model):
    # Ensure image is in RGB mode (e.g., if pasted PNG has transparency)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    # Preprocess
    img = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    img_array = np.array(img)
    img_array = img_array.astype('float32') / 255.0 # Normalize [0,1]
    img_array = np.expand_dims(img_array, axis=0) # Batch dimension
    
    # Predict
    predictions = model.predict(img_array)
    return predictions[0]

# UI Layout
st.markdown("---")
col_up, col_paste = st.columns([1, 1], gap="medium")

with col_up:
    st.subheader("📁 Upload File")
    uploaded_file = st.file_uploader("Drag and drop or browse...", type=["jpg", "jpeg", "png"])

with col_paste:
    st.subheader("📋 Clipboard")
    st.write("Click below and paste an image")
    pasted_image_data = paste_image_button(
        label="Click to Paste Image",
        background_color="#4CAF50",
        hover_background_color="#45a049",
        errors="ignore"
    )

image = None
if uploaded_file is not None:
    image = Image.open(uploaded_file)
elif pasted_image_data is not None and pasted_image_data.image_data:
    image = pasted_image_data.image_data

if image is not None:
    # Display Image
    col_img, col_res = st.columns([1, 1])
    
    with col_img:
        st.image(image, caption='Target Image', use_container_width=True)
    
    with col_res:
        st.markdown("### Analysis")
        if st.button("Classify Waste"):
            with st.spinner('Analyzing patterns...'):
                if model:
                    probs = predict_image(image, model)
                    pred_class_index = np.argmax(probs)
                    pred_class = labels[pred_class_index]
                    confidence = probs[pred_class_index]
                    
                    # Display Result
                    st.markdown(f"""
                        <div class="prediction-box">
                            <h2 style="color: #2c3e50;">{pred_class.title()}</h2>
                            <p style="font-size: 18px; color: #7f8c8d;">Confidence: <b>{confidence*100:.1f}%</b></p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Visualization of probabilities
                    st.markdown("#### Confidence Breakdown")
                    # Get top 3
                    top_3_indices = np.argsort(probs)[-3:][::-1]
                    
                    for idx in top_3_indices:
                        class_name = labels[idx].title()
                        score = probs[idx]
                        st.markdown(f"**{class_name}**")
                        st.progress(float(score))
                else:
                    st.error("Model not loaded.")

# Sidebar Info
st.sidebar.title("About RecycleVision")
st.sidebar.info(
    "This AI model uses MobileNetV2 architecture fine-tuned on an expanded garbage dataset. "
    "It helps identify recyclable materials and general waste."
)
st.sidebar.markdown("---")
st.sidebar.subheader("Supported Classes")
st.sidebar.write("♻️ Cardboard, Glass, Metal, Paper, Plastic, and Trash.")
st.sidebar.caption("v2.2 | Built with TensorFlow & Streamlit")

