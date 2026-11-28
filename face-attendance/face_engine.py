"""Face detection (YuNet) + face recognition (SFace) wrapped in one class."""
import cv2
import numpy as np

from config import (
    COSINE_THRESHOLD,
    DETECTOR_MODEL,
    RECOGNIZER_MODEL,
    SCORE_THRESHOLD,
)


class FaceEngine:
    def __init__(self):
        for model in (DETECTOR_MODEL, RECOGNIZER_MODEL):
            if not model.exists():
                raise FileNotFoundError(
                    f"Missing model file: {model.name}. Run: python download_models.py"
                )
        self.detector = cv2.FaceDetectorYN.create(
            str(DETECTOR_MODEL), "", (320, 320), SCORE_THRESHOLD, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")

    def detect(self, frame):
        """Return an array of faces. Each row: x, y, w, h, 10 landmark values, score."""
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return [] if faces is None else faces

    def embed(self, frame, face):
        """Align the face and return a normalised 128-d embedding."""
        aligned = self.recognizer.alignCrop(frame, face)
        feature = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return feature / (np.linalg.norm(feature) + 1e-10)

    @staticmethod
    def match(embedding, gallery):
        """Find the best matching person. Returns (person_id, name, score).

        person_id is None when nobody is similar enough.
        """
        best_id, best_name, best_score = None, "Unknown", -1.0
        for person_id, (name, vectors) in gallery.items():
            score = float(np.max(vectors @ embedding))  # cosine similarity
            if score > best_score:
                best_id, best_name, best_score = person_id, name, score
        if best_score < COSINE_THRESHOLD:
            return None, "Unknown", best_score
        return best_id, best_name, best_score
