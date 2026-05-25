import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────
# Path Setup
# ──────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# ──────────────────────────────────────────────────────────────────────────
# Emotion Configuration
# ──────────────────────────────────────────────────────────────────────────
# Text (RoBERTa) emotions
TEXT_EMOTIONS = [
    "happiness", "sadness", "worry", "love", "surprise",
    "fear", "anger", "enthusiasm", "fun", "boredom",
    "hate", "empty", "neutral", "relief"
]

# Image (CNN) emotions
IMAGE_EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Combined emoji mappings
EMOTION_TO_EMOJI = {
    # Text emotions
    "happiness": "😊", "happy": "😊", "joy": "😄", "fun": "🎉",
    "sadness": "😢", "sad": "😢", "boredom": "😐", "empty": "⬜",
    "worry": "😟", "fear": "😨", "anger": "😠", "hate": "💢",
    "love": "❤️", "enthusiasm": "🔥", "relief": "😌",
    "surprise": "😮", "neutral": "😐",
    # Image emotions
    "angry": "😠", "disgust": "🤢",
}

# Emotion colors
EMOTION_COLORS = {
    "happy": "#FFD700", "happiness": "#FFD700", "joy": "#FFD700",
    "sadness": "#4A90E2", "sad": "#4A90E2",
    "worry": "#9B59B6", "fear": "#9B59B6",
    "anger": "#E74C3C", "angry": "#E74C3C", "hate": "#E74C3C",
    "love": "#E91E63",
    "surprise": "#FF9800",
    "neutral": "#95A5A6", "boredom": "#95A5A6", "empty": "#95A5A6",
    "enthusiasm": "#FF5722", "fun": "#FF5722",
    "relief": "#4CAF50",
    "disgust": "#8BC34A",
}


# ──────────────────────────────────────────────────────────────────────────
# Data Formatting
# ──────────────────────────────────────────────────────────────────────────
def probabilities_to_df(probs: dict) -> pd.DataFrame:
    """
    Convert probability dictionary to sorted DataFrame.

    Args:
        probs: Dictionary mapping emotion labels to probabilities

    Returns:
        DataFrame sorted by confidence (descending)
    """
    return pd.DataFrame(
        [{"Emotion": k, "Confidence": v} for k, v in probs.items()]
    ).sort_values("Confidence", ascending=False)


def build_bar_chart(probs: dict, title: str = "Emotion Probability Distribution"):
    """
    Create a Plotly bar chart for emotion probabilities.

    Args:
        probs: Probability dictionary
        title: Chart title

    Returns:
        Plotly figure object
    """
    df = probabilities_to_df(probs)
    colors = [EMOTION_COLORS.get(e, "#7f8c8d") for e in df["Emotion"]]

    fig = px.bar(
        df,
        x="Emotion",
        y="Confidence",
        color="Emotion",
        text=df["Confidence"].apply(lambda x: f"{x:.2%}"),
        color_discrete_sequence=colors,
        title=title,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        yaxis=dict(range=[0, 1], title="Confidence"),
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_pie_chart(probs: dict, title: str = "Emotion Distribution"):
    """
    Create a Plotly pie/donut chart for emotion distribution.

    Args:
        probs: Probability dictionary
        title: Chart title

    Returns:
        Plotly figure object
    """
    df = probabilities_to_df(probs)
    colors = [EMOTION_COLORS.get(e, "#7f8c8d") for e in df["Emotion"]]

    fig = px.pie(
        df,
        values="Confidence",
        names="Emotion",
        hole=0.45,
        title=title,
        color_discrete_sequence=colors,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>%{value:.1%}<extra></extra>",
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        showlegend=False,
    )
    return fig


def emotion_to_emoji(emotion: str) -> str:
    """
    Map emotion label to corresponding emoji.

    Args:
        emotion: Emotion label string

    Returns:
        Emoji string (or sparkle if not found)
    """
    return EMOTION_TO_EMOJI.get(emotion.lower(), "✨")


def format_confidence(confidence: float) -> str:
    """Format confidence as percentage string."""
    return f"{confidence:.1%}"


# ──────────────────────────────────────────────────────────────────────────
# Image Utilities
# ──────────────────────────────────────────────────────────────────────────
def resize_image(image: Image.Image, max_size: int = 400) -> Image.Image:
    """
    Resize image while maintaining aspect ratio.

    Args:
        image: PIL Image
        max_size: Maximum width/height in pixels

    Returns:
        Resized PIL Image
    """
    ratio = min(max_size / image.width, max_size / image.height)
    if ratio < 1:
        new_size = (int(image.width * ratio), int(image.height * ratio))
        return image.resize(new_size, Image.Resampling.LANCZOS)
    return image


def load_css(css_file: str) -> str:
    """
    Load CSS content from file.

    Args:
        css_file: Path to CSS file relative to assets directory

    Returns:
        CSS string wrapped in <style> tags (or empty string if file not found)
    """
    abs_css = BASE_DIR / "assets" / css_file
    try:
        with open(abs_css, "r", encoding="utf-8") as f:
            return f"<style>{f.read()}</style>"
    except FileNotFoundError:
        return ""


# ──────────────────────────────────────────────────────────────────────────
# Prediction History Management
# ──────────────────────────────────────────────────────────────────────────
def add_prediction_to_history(
    history: List[Dict],
    prediction: Dict,
    text_input: Optional[str] = None,
    image_input: Optional[Image.Image] = None,
    model_type: str = "text"
) -> None:
    """
    Add a prediction result to session history.

    Args:
        history: History list (mutated in-place)
        prediction: Prediction result dictionary
        text_input: Original text input (for text predictions)
        image_input: Original image (for image predictions)
        model_type: Either "text" or "image"
    """
    entry = {
        "timestamp": pd.Timestamp.now().strftime("%H:%M:%S"),
        "model": model_type,
        "predicted_emotion": prediction.get("predicted_emotion") or prediction.get("emotion"),
        "confidence": prediction.get("confidence", 0),
    }
    if model_type == "text" and text_input:
        entry["text"] = text_input[:100]  # Limit text length
    elif model_type == "image" and image_input:
        entry["image"] = resize_image(image_input, 100)

    history.insert(0, entry)
    # Keep only last 100 entries
    if len(history) > 100:
        history.pop()


def get_emotion_gradient(emotion: str) -> str:
    """
    Get CSS gradient for emotion display card.

    Args:
        emotion: Emotion label

    Returns:
        CSS gradient string
    """
    color = EMOTION_COLORS.get(emotion.lower(), "#7f8c8d")
    return f"linear-gradient(135deg, {color} 0%, #2c3e50 100%)"
