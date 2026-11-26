
from pathlib import Path
from ultralytics import YOLO
import os


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best.pt"

MODEL_PATH = Path(
    os.getenv("YOLO_MODEL_PATH", str(DEFAULT_MODEL_PATH))
)

MODEL_NAME = "YOLO11n"

CLASS_NAMES = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40"
}


# --------------------------------------------------
# 2. MODEL MANAGER
# --------------------------------------------------

class ModelManager:

    def __init__(self, model_path=MODEL_PATH):

        self.model_path = Path(model_path)
        self.model = None
        self.loaded = False
        self.error = None

    # --------------------------------------------------
    # 3. CHECK MODEL AVAILABILITY
    # --------------------------------------------------

    def is_available(self):

        return self.model_path.is_file()

    # --------------------------------------------------
    # 4. LOAD MODEL
    # --------------------------------------------------

    def load_model(self):

        if self.loaded and self.model is not None:
            return self.model

        if not self.is_available():
            self.error = (
                f"Model weights not found: {self.model_path}"
            )
            return None

        try:

            self.model = YOLO(str(self.model_path))

            self.loaded = True
            self.error = None

            print(f"{MODEL_NAME} loaded successfully.")
            print(f"Model path: {self.model_path}")

            return self.model

        except Exception as exc:

            self.model = None
            self.loaded = False
            self.error = str(exc)

            print(f"Model loading failed: {exc}")

            return None

    # --------------------------------------------------
    # 5. GET LOADED MODEL
    # --------------------------------------------------

    def get_model(self):

        if self.model is None:
            return self.load_model()

        return self.model

    # --------------------------------------------------
    # 6. MODEL STATUS
    # --------------------------------------------------

    def get_status(self):

        return {
            "model_name": MODEL_NAME,
            "model_path": str(self.model_path),
            "weights_available": self.is_available(),
            "loaded": self.loaded,
            "status": (
                "loaded"
                if self.loaded
                else "not_loaded"
            ),
            "error": self.error
        }


# --------------------------------------------------
# 7. SHARED MODEL INSTANCE
# --------------------------------------------------

model_manager = ModelManager()

