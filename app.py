import sys
from pathlib import Path
from typing import Dict
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
import io

# Add backend path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

from text_inference import TextEmotionPredictor
from image_inference import ImageEmotionPredictor

# Page config
st.set_page_config(
    page_title="Unified Emotion Recognition",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load CSS
css_path = Path(__file__).resolve().parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ===== MODEL LOADING =====
@st.cache_resource
def load_text_model():
    model_path = str(ROOT / "models" / "roberta_emotion_model")
    return TextEmotionPredictor(model_path=model_path)

@st.cache_resource
def load_image_model():
    model_path = str(ROOT / "models")
    return ImageEmotionPredictor(model_path=model_path)

# Load models
text_predictor = load_text_model()
image_predictor = load_image_model()

# ===== SIDEBAR =====
st.sidebar.title("🎭 Emotion Dashboard")
st.sidebar.markdown("Unified emotion recognition — **Text + Image**")

# Model selection
mode = st.sidebar.radio(
    "Select Mode",
    ["📝 Text Emotion", "📸 Image Emotion"],
    help="Switch between text and image emotion recognition"
)

st.sidebar.markdown("---")
st.sidebar.subheader("System Info")
st.sidebar.write(f"**Text Model:** RoBERTa")
st.sidebar.write(f"**Image Model:** CNN (48×48)")
st.sidebar.write(f"**Device:** CPU")

if mode == "📝 Text Emotion":
    st.sidebar.markdown("**Supported emotions:**")
    emotions = list(text_predictor.id_to_emotion.values()) if text_predictor.id_to_emotion else ["Loading..."]
    st.sidebar.write(", ".join(emotions))
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Try Examples")
    examples = [
        "I am so happy and excited today!",
        "I feel worried about my exam.",
        "I love this project so much!",
        "This is terrible and I hate it.",
    ]
    selected_example = st.sidebar.selectbox("Choose example", [""] + examples, key="text_example")

else:
    st.sidebar.markdown("**Supported emotions:**")
    emotions = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    st.sidebar.write(", ".join(emotions))

# ===== SESSION STATE =====
if "text_history" not in st.session_state:
    st.session_state.text_history = []
if "image_history" not in st.session_state:
    st.session_state.image_history = []

# ===== MAIN TITLE =====
st.markdown(f'<div class="main-title">{mode.split(" ", 1)[1]} Recognition</div>', unsafe_allow_html=True)

# ===== TEXT MODE =====
if mode == "📝 Text Emotion":
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.subheader("Enter Text")
        text_input = st.text_area(
            "Type a sentence or paragraph:",
            value=selected_example if 'selected_example' in locals() else "",
            placeholder="Example: I feel very happy today!",
            height=160,
            key="text_input"
        )
        predict_btn = st.button("🔍 Predict Emotion", type="primary", key="text_predict")
    
    with col2:
        st.subheader("Result")
        
        if predict_btn:
            if not text_input.strip():
                st.warning("⚠️ Please enter some text first.")
            else:
                with st.spinner("Analyzing emotions..."):
                    result = text_predictor.predict(text_input)
                
                # Result box
                st.markdown(f"""
                    <div class="result-box">
                        <h2>Predicted: {result['predicted_emotion'].upper()}</h2>
                        <p><strong>Confidence:</strong> {result['confidence']:.2%}</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Bar chart
                fig = go.Figure(data=[
                    go.Bar(
                        x=list(result["probabilities"].values()),
                        y=list(result["probabilities"].keys()),
                        orientation='h',
                        marker_color='#FF6B6B',
                        text=[f"{v:.2%}" for v in result["probabilities"].values()],
                        textposition='outside'
                    )
                ])
                fig.update_layout(
                    title="Emotion Probability Distribution",
                    xaxis_title="Probability",
                    xaxis_tickformat=".0%",
                    height=300,
                    margin=dict(l=0, r=50, t=40, b=0)
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Save to history
                st.session_state.text_history.append({
                    "text": text_input[:100] + "...",
                    "emotion": result["predicted_emotion"],
                    "confidence": f"{result['confidence']:.2%}"
                })
    
    # History
    st.markdown("---")
    st.subheader("📜 Recent Predictions")
    if st.session_state.text_history:
        df = pd.DataFrame(st.session_state.text_history)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No predictions yet. Enter text above to get started!")

# ===== IMAGE MODE =====
else:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image with a face:",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Upload a facial image for emotion detection"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            predict_btn = st.button("🔍 Predict Emotion", type="primary", key="image_predict")
    
    with col2:
        st.subheader("Result")
        
        if uploaded_file and predict_btn:
            with st.spinner("Analyzing facial emotions..."):
                try:
                    # Process image
                    image = Image.open(uploaded_file)
                    result = image_predictor.predict(image)
                    
                    # Result box
                    st.markdown(f"""
                        <div class="result-box">
                            <h2>{result['emoji']} {result['emotion'].upper()}</h2>
                            <p><strong>Confidence:</strong> {result['confidence']:.2%}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Bar chart
                    fig = go.Figure(data=[
                        go.Bar(
                            x=list(result["all_scores"].values()),
                            y=list(result["all_scores"].keys()),
                            orientation='h',
                            marker_color=[get_emotion_color(e) for e in result["all_scores"].keys()],
                            text=[f"{v:.2%}" for v in result["all_scores"].values()],
                            textposition='outside'
                        )
                    ])
                    fig.update_layout(
                        title="Emotion Score Distribution",
                        xaxis_title="Score",
                        xaxis_tickformat=".0%",
                        height=300,
                        margin=dict(l=0, r=50, t=40, b=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Top 3
                    st.markdown("**Top 3 Emotions:**")
                    sorted_emotions = sorted(result["all_scores"].items(), key=lambda x: x[1], reverse=True)[:3]
                    for i, (emotion, score) in enumerate(sorted_emotions, 1):
                        st.write(f"{i}. {get_emotion_emoji(emotion)} {emotion}: {score:.2%}")
                    
                    # Save to history
                    st.session_state.image_history.append({
                        "filename": uploaded_file.name,
                        "emotion": result["emotion"],
                        "confidence": f"{result['confidence']:.2%}"
                    })
                    
                except Exception as e:
                    st.error(f"Error processing image: {str(e)}")
                    st.info("Make sure the image contains a clear face and try again.")
    
    # History
    st.markdown("---")
    st.subheader("📜 Recent Predictions")
    if st.session_state.image_history:
        df = pd.DataFrame(st.session_state.image_history)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No predictions yet. Upload an image above to get started!")

# ===== HELPER FUNCTIONS =====
def get_emotion_color(emotion: str) -> str:
    colors = {
        "angry": "#FF4444", "disgust": "#88CC88", "fear": "#AA88CC",
        "happy": "#FFCC00", "sad": "#4488FF", "surprise": "#FF8844",
        "neutral": "#AAAAAA",
    }
    return colors.get(emotion.lower(), "#888888")

def get_emotion_emoji(emotion: str) -> str:
    emojis = {
        "angry": "😠", "disgust": "🤢", "fear": "😨",
        "happy": "😄", "sad": "😢", "surprise": "😲", "neutral": "😐"
    }
    return emojis.get(emotion.lower(), "🤔")

# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #888;">Unified Emotion Recognition System | Text + Image</p>',
    unsafe_allow_html=True
)