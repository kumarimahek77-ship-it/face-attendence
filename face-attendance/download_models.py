"""Download the two ONNX models from the OpenCV Zoo (run once)."""
import urllib.request

from config import DETECTOR_MODEL, MODELS_DIR, RECOGNIZER_MODEL

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
FILES = {
    DETECTOR_MODEL: f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_MODEL: f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

MODELS_DIR.mkdir(exist_ok=True)
for path, url in FILES.items():
    if path.exists():
        print(f"Already have {path.name}")
        continue
    print(f"Downloading {path.name} ...")
    urllib.request.urlretrieve(url, path)
    print("  done")

print("All models ready.")
