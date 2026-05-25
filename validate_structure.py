#!/usr/bin/env python
"""
Quick validation script for Unified Emotion App structure and imports.
Run from the unified-emotion-app directory.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# ── Check directory structure ────────────────────────────────────────
expected_dirs = {
    "backend": PROJECT_ROOT / "backend",
    "models": PROJECT_ROOT / "models",
    "assets": PROJECT_ROOT / "assets",
    "k8s": PROJECT_ROOT / "k8s",
}

expected_files = {
    "app.py": PROJECT_ROOT / "app.py",
    "utils.py": PROJECT_ROOT / "utils.py",
    "requirements.txt": PROJECT_ROOT / "requirements.txt",
    "Dockerfile": PROJECT_ROOT / "Dockerfile",
    ".dockerignore": PROJECT_ROOT / ".dockerignore",
    ".gcloudignore": PROJECT_ROOT / ".gcloudignore",
    "backend/__init__.py": PROJECT_ROOT / "backend" / "__init__.py",
    "backend/text_inference.py": PROJECT_ROOT / "backend" / "text_inference.py",
    "backend/image_inference.py": PROJECT_ROOT / "backend" / "image_inference.py",
    "models/roberta_emotion_model/config.json": PROJECT_ROOT / "models" / "roberta_emotion_model" / "config.json",
    "models/roberta_emotion_model/model.safetensors": PROJECT_ROOT / "models" / "roberta_emotion_model" / "model.safetensors",
    "models/roberta_emotion_model/tokenizer.json": PROJECT_ROOT / "models" / "roberta_emotion_model" / "tokenizer.json",
    "models/cnn_emotion_model.h5": PROJECT_ROOT / "models" / "cnn_emotion_model.h5",
    "assets/style.css": PROJECT_ROOT / "assets" / "style.css",
    "k8s/deployment.yaml": PROJECT_ROOT / "k8s" / "deployment.yaml",
    "k8s/service.yaml": PROJECT_ROOT / "k8s" / "service.yaml",
}

print("=" * 60)
print("  Unified Emotion App — Structure Validation")
print("=" * 60)

all_ok = True

print("\n[1] Expected Directories:")
for name, path in expected_dirs.items():
    exists = path.is_dir()
    status = "[OK]" if exists else "[FAIL]"
    print(f"    {status} {name}/")
    all_ok = all_ok and exists

print("\n[2] Expected Files:")
for name, path in expected_files.items():
    exists = path.exists()
    status = "[OK]" if exists else "[FAIL]"
    print(f"    {status} {name}")
    all_ok = all_ok and exists

# ── Check Python imports ───────────────────────────────────────────
print("\n[3] Python Imports:")

try:
    sys.path.insert(0, str(PROJECT_ROOT))
    from backend.text_inference import TextEmotionPredictor
    print("    [OK] backend.text_inference.TextEmotionPredictor")
except Exception as e:
    print(f"    [FAIL] backend.text_inference — {e}")
    all_ok = False

try:
    from backend.image_inference import ImageEmotionPredictor
    print("    [OK] backend.image_inference.ImageEmotionPredictor")
except Exception as e:
    print(f"    [FAIL] backend.image_inference — {e}")
    all_ok = False

try:
    from utils import build_bar_chart, build_pie_chart, emotion_to_emoji
    print("    [OK] utils (core utilities)")
except Exception as e:
    print(f"    [FAIL] utils — {e}")
    all_ok = False

# ── Summary ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
if all_ok:
    print("  [OK] All checks passed! Structure is valid.")
else:
    print("  [FAIL] Some checks failed. Please review above.")
print("=" * 60)

sys.exit(0 if all_ok else 1)
