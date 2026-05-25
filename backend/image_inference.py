import os
from pathlib import Path
from typing import Dict, List, Union, Optional

import numpy as np
from PIL import Image


# ═══════════════════════════════════════════════════════════════
# EMOTION CONFIGURATION (for CNN/FER model)
# ═══════════════════════════════════════════════════════════════
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTION_EMOJIS = {
    "angry": "😠", "disgust": "🤢", "fear": "😨",
    "happy": "😄", "sad": "😢", "surprise": "😲", "neutral": "😐"
}
EMOTION_COLORS = {
    "angry": "#FF4444", "disgust": "#88CC88", "fear": "#AA88CC",
    "happy": "#FFCC00", "sad": "#4488FF", "surprise": "#FF8844", "neutral": "#AAAAAA"
}


def _check_tensorflow() -> tuple:
    """
    Check if TensorFlow is installed.

    Returns:
        Tuple of (available: bool, message: str)
    """
    try:
        import tensorflow as tf
        version = tf.__version__
        return True, f"TensorFlow {version} available"
    except ImportError:
        msg = (
            "TensorFlow is not installed.\n\n"
            "Install with: pip install tensorflow\n\n"
            "For GPU support (optional):\n"
            "  Linux/WSL2: pip install tensorflow[and-cuda]\n"
            "  Windows GPU: pip install tensorflow-directml-plugin"
        )
        return False, msg


TF_AVAILABLE, TF_MESSAGE = _check_tensorflow()


class KerasEmotionPredictor:
    """
    CNN-based emotion predictor using TensorFlow/Keras.
    Uses a pre-trained model on FER2013 dataset for facial emotion recognition.
    """

    def __init__(self, model_path: str, weights_file: str = "cnn_emotion_model.h5"):
        """
        Initialize the CNN emotion predictor.

        Args:
            model_path: Directory containing the model weights file
            weights_file: Name of the .h5 weights file (default: cnn_emotion_model.h5)

        Raises:
            ImportError: If TensorFlow is not installed
            FileNotFoundError: If model weights file is not found
        """
        if not TF_AVAILABLE:
            raise ImportError(TF_MESSAGE)

        import tensorflow as tf
        self.tf = tf
        self.IMAGE_SIZE = 48

        weights_path = os.path.join(model_path, weights_file)
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Model file not found: {weights_path}\n"
                f"Ensure 'cnn_emotion_model.h5' is in the model directory."
            )

        self.model = self.tf.keras.models.load_model(weights_path)
        print(f"[inference] CNN model loaded from: {weights_path}")
        print(f"[inference]   Input shape:  {self.model.input_shape}")
        print(f"[inference]   Output shape: {self.model.output_shape}")

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """
        Preprocess image: convert to grayscale, resize to 48x48, normalize to [0, 1].

        Args:
            image: PIL Image

        Returns:
            Preprocessed array with shape (1, 48, 48, 1)
        """
        img = image.convert("L").resize((self.IMAGE_SIZE, self.IMAGE_SIZE))
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr.reshape(1, self.IMAGE_SIZE, self.IMAGE_SIZE, 1)

    def predict(self, image_input: Union[str, Image.Image]) -> Dict:
        """
        Predict emotion from a single image.

        Args:
            image_input: Path to image file or PIL Image object

        Returns:
            Dictionary containing:
                - emotion: Predicted emotion label
                - emoji: Corresponding emoji
                - color: Color associated with the emotion
                - confidence: Confidence score (0-1)
                - all_scores: Full probability distribution
                - predicted_class: Predicted class index
        """
        image = Image.open(image_input) if isinstance(image_input, str) else image_input
        arr = self._preprocess(image)
        preds = self.model.predict(arr, verbose=0)[0]

        predicted_class = int(np.argmax(preds))
        predicted_label = EMOTION_LABELS[predicted_class]
        confidence = float(preds[predicted_class])

        all_scores = {
            label: round(float(score), 4)
            for label, score in zip(EMOTION_LABELS, preds)
        }

        return {
            "emotion": predicted_label,
            "emoji": EMOTION_EMOJIS[predicted_label],
            "color": EMOTION_COLORS[predicted_label],
            "confidence": confidence,
            "all_scores": all_scores,
            "predicted_class": predicted_class,
        }

    def predict_batch(self, image_inputs: List[Union[str, Image.Image]]) -> List[Dict]:
        """Predict emotions for multiple images."""
        return [self.predict(img) for img in image_inputs]

    def top_k(self, image_input: Union[str, Image.Image], k: int = 3) -> List[Dict]:
        """
        Get top-k predictions for an image.

        Args:
            image_input: Path to image file or PIL Image
            k: Number of top predictions to return

        Returns:
            List of dictionaries with emotion, emoji, and confidence
        """
        result = self.predict(image_input)
        sorted_scores = sorted(
            result["all_scores"].items(), key=lambda x: x[1], reverse=True
        )[:k]
        return [
            {"emotion": label, "emoji": EMOTION_EMOJIS[label], "confidence": score}
            for label, score in sorted_scores
        ]


class ImageEmotionPredictor:
    """
    Unified image emotion predictor using CNN (TensorFlow/Keras).
    """

    def __init__(self, model_path: str = None, weights_file: str = None):
        """
        Initialize the image emotion predictor.

        Args:
            model_path: Directory containing model weights
            weights_file: Name of weights file (auto-detected if None)
        """
        if model_path is None:
            model_path = "models"
        if weights_file is None:
            weights_file = self._auto_detect_weights(model_path)
        self.backend = KerasEmotionPredictor(model_path, weights_file)

    def _auto_detect_weights(self, model_path: str) -> str:
        """Auto-detect the model weights file."""
        candidates = ["cnn_emotion_model.h5", "model.h5", "model.keras"]
        for cand in candidates:
            if os.path.exists(os.path.join(model_path, cand)):
                print(f"[inference] Auto-detected model: {cand}")
                return cand
        if os.path.isdir(model_path):
            h5s = [f for f in os.listdir(model_path) if f.endswith(".h5")]
            if h5s:
                print(f"[inference] Using fallback model: {h5s[0]}")
                return h5s[0]
        raise FileNotFoundError(
            f"No model file found in: {model_path}\n"
            f"Expected one of: {candidates}"
        )

    def predict(self, image_input: Union[str, Image.Image]) -> Dict:
        """Predict emotion from image."""
        return self.backend.predict(image_input)

    def predict_batch(self, image_inputs: List[Union[str, Image.Image]]) -> List[Dict]:
        """Batch prediction."""
        return self.backend.predict_batch(image_inputs)

    def top_k(self, image_input: Union[str, Image.Image], k: int = 3) -> List[Dict]:
        """Top-k predictions."""
        return self.backend.top_k(image_input, k)
