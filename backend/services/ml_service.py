"""
ML Inference Service
Loads trained models and runs predictions.
Falls back to simulation if models not yet trained.
"""
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.settings import CROP_MODEL_PATH, DISEASE_MODEL_PATH
from data.datasets.crop_knowledge_base import (
    CROP_LABELS, DISEASE_LABELS, DISEASE_DATABASE, CROP_DATABASE
)
from ml.preprocessing.image_processor import preprocess_for_model, assess_image_quality


class ModelInferenceService:

    def __init__(self):
        self.crop_model    = None
        self.disease_model = None
        self._load_models()

    def _load_models(self):
        try:
            import tensorflow as tf
            crop_path    = Path(CROP_MODEL_PATH)
            disease_path = Path(DISEASE_MODEL_PATH)

            if crop_path.exists():
                self.crop_model = tf.keras.models.load_model(str(crop_path))
                print(f"[ML] Crop classifier loaded ✓")
            else:
                print(f"[ML] Crop model not found — simulation mode")

            if disease_path.exists():
                self.disease_model = tf.keras.models.load_model(str(disease_path))
                print(f"[ML] Disease detector loaded ✓")
            else:
                print(f"[ML] Disease model not found — simulation mode")

        except ImportError:
            print("[ML] TensorFlow not installed — simulation mode")
        except Exception as e:
            print(f"[ML] Load error: {e} — simulation mode")

    # ── Crop Prediction ───────────────────────────────────

    def predict_crop(self, image_bytes: bytes) -> dict:
        img_tensor = preprocess_for_model(image_bytes)

        if self.crop_model is not None:
            probs      = self.crop_model.predict(img_tensor, verbose=0)[0]
            top_idx    = int(np.argmax(probs))
            confidence = float(probs[top_idx])
            top3       = np.argsort(probs)[::-1][:3]
            top_preds  = [
                {"crop": CROP_LABELS[i], "confidence": round(float(probs[i]) * 100, 2)}
                for i in top3
            ]
        else:
            # Simulation: use hue of image as proxy
            import cv2
            nparr = np.frombuffer(image_bytes, np.uint8)
            img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            hue   = float(np.mean(
                cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0]
            )) if img is not None else 90.0

            top_idx    = int(hue * len(CROP_LABELS) / 180) % len(CROP_LABELS)
            confidence = 0.72
            top_preds  = [
                {"crop": CROP_LABELS[top_idx],                           "confidence": 72.0},
                {"crop": CROP_LABELS[(top_idx + 1) % len(CROP_LABELS)], "confidence": 15.0},
                {"crop": CROP_LABELS[(top_idx + 2) % len(CROP_LABELS)], "confidence": 8.0},
            ]

        return {
            "crop_name":       CROP_LABELS[top_idx],
            "confidence":      round(confidence * 100, 2),
            "top_predictions": top_preds,
            "model_mode":      "trained" if self.crop_model else "simulation"
        }

    # ── Disease Prediction ────────────────────────────────

    def predict_disease(self, image_bytes: bytes, crop_name: str = None) -> dict:
        img_tensor = preprocess_for_model(image_bytes)

        if self.disease_model is not None:
            probs        = self.disease_model.predict(img_tensor, verbose=0)[0]
            top_idx      = int(np.argmax(probs))
            confidence   = float(probs[top_idx])
            disease_name = DISEASE_LABELS[top_idx]
        else:
            import cv2
            nparr = np.frombuffer(image_bytes, np.uint8)
            img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            disease_name = "Healthy"
            confidence   = 0.78

            if img is not None:
                hsv         = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                brown_mask  = cv2.inRange(
                    hsv, np.array([10, 50, 50]), np.array([20, 255, 200])
                )
                brown_ratio = np.sum(brown_mask > 0) / (img.shape[0] * img.shape[1])

                if brown_ratio > 0.1:
                    crop_disease_map = {
                        "Tomato":  "Tomato Early Blight",
                        "Potato":  "Potato Late Blight",
                        "Rice":    "Rice Blast",
                        "Wheat":   "Wheat Rust (Stem Rust)",
                        "Maize":   "Maize Northern Leaf Blight",
                        "Cotton":  "Cotton Bollworm",
                        "Soybean": "Soybean Rust"
                    }
                    disease_name = crop_disease_map.get(crop_name, "Tomato Early Blight")
                    confidence   = min(0.65 + brown_ratio * 0.3, 1.0)

        db  = DISEASE_DATABASE.get(disease_name, DISEASE_DATABASE["Healthy"])
        det = disease_name != "Healthy"

        return {
            "disease_detected":     det,
            "disease_name":         disease_name if det else None,
            "confidence":           round(confidence * 100, 2),
            "pathogen":             db["pathogen"] if det else None,
            "symptoms":             db["symptoms"],
            "recommended_medicine": db["recommended_medicine"],
            "prevention":           db["prevention"],
            "severity":             db["severity"],
            "model_mode":           "trained" if self.disease_model else "simulation"
        }

    # ── Full Pipeline ─────────────────────────────────────

    def analyze_image(self, image_bytes: bytes) -> dict:
        crop    = self.predict_crop(image_bytes)
        disease = self.predict_disease(image_bytes, crop["crop_name"])
        quality = assess_image_quality(image_bytes)
        info    = CROP_DATABASE.get(crop["crop_name"], {})

        return {
            "crop":    crop,
            "disease": disease,
            "quality": quality,
            "crop_info": {
                "scientific_name":   info.get("scientific_name"),
                "ideal_temperature": f"{info.get('ideal_temperature_min')}–{info.get('ideal_temperature_max')}°C",
                "ideal_soil":        ", ".join(info.get("ideal_soil", [])),
                "water_requirement": info.get("water_requirement"),
                "growth_duration":   info.get("growth_duration_days"),
                "best_regions":      info.get("best_regions", []),
                "description":       info.get("description")
            }
        }


# Singleton — loaded once at startup
inference_service = ModelInferenceService()