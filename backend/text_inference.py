import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class TextEmotionPredictor:
    """
    RoBERTa-based text emotion predictor.
    Uses a fine-tuned transformer model for multi-class emotion classification from text.
    """

    def __init__(self, model_path: str = "models/roberta_emotion_model"):
        """
        Initialize the text emotion predictor.

        Args:
            model_path: Path to the RoBERTa emotion model directory
                        (contains config.json, model.safetensors, tokenizer files)
        """
        self.model_path = Path(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.model = None
        self.id_to_emotion: Dict[int, str] = {}
        self.emotion_to_id: Dict[str, int] = {}

        self._load_assets()

    def _load_assets(self):
        """Load tokenizer, model, and emotion mapping."""
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_path))
        self.model.to(self.device)
        self.model.eval()

        # Load emotion mapping if available
        mapping_file = self.model_path / "emotion_mapping.json"
        if mapping_file.exists():
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)

            self.emotion_to_id = mapping.get("emotion_to_id", {})
            raw_id_to_emotion = mapping.get("id_to_emotion", {})
            self.id_to_emotion = {int(k): v for k, v in raw_id_to_emotion.items()}
        else:
            # Fallback from model config
            if hasattr(self.model.config, "id2label") and self.model.config.id2label:
                self.id_to_emotion = {int(k): v for k, v in self.model.config.id2label.items()}
            else:
                self.id_to_emotion = {}

    def predict(self, text: str) -> Dict:
        """
        Predict emotion from text input.

        Args:
            text: Input text string

        Returns:
            Dictionary containing:
                - predicted_emotion: The top predicted emotion label
                - confidence: Confidence score for the prediction (0-1)
                - probabilities: Full probability distribution over all emotions
                - top_probs: Sorted list of (emotion, probability) tuples
        """
        encoding = self.tokenizer(
            text,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)[0]

        predicted_id = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_id].item())

        if self.id_to_emotion:
            predicted_emotion = self.id_to_emotion.get(predicted_id, str(predicted_id))
            probs = {
                self.id_to_emotion.get(i, str(i)): float(probabilities[i].item())
                for i in range(len(probabilities))
            }
        else:
            predicted_emotion = str(predicted_id)
            probs = {str(i): float(probabilities[i].item()) for i in range(len(probabilities))}

        top_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

        return {
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "probabilities": probs,
            "top_probs": top_probs
        }

    def get_emotions(self) -> List[str]:
        """Return list of supported emotion labels."""
        return list(self.id_to_emotion.values()) if self.id_to_emotion else []

