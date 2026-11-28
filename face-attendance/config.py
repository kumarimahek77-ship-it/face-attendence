"""Central settings for the face attendance system."""
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "attendance.db"

DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# Detection: minimum confidence for a face to be accepted (0-1)
SCORE_THRESHOLD = 0.8

# Recognition: minimum cosine similarity to accept a match.
# OpenCV's SFace docs suggest 0.363. A higher value (0.40-0.50) means fewer
# false matches but more "Unknown" results. Tune this for your camera/lighting.
COSINE_THRESHOLD = 0.40

CAMERA_INDEX = 0          # 0 = default webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
