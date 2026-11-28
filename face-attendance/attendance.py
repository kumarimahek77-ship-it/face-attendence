"""Run live face recognition and mark attendance automatically.

Usage:
    python attendance.py

Keys:  q = quit    r = reload registered people from the database
"""
import time

import cv2

from config import CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH
from database import init_db, load_gallery, mark_attendance
from face_engine import FaceEngine

GREEN = (0, 200, 0)
RED = (0, 0, 220)


def main():
    init_db()
    engine = FaceEngine()
    gallery = load_gallery()
    if not gallery:
        raise SystemExit("No registered people. Run register_face.py first.")
    print(f"Loaded {len(gallery)} registered people.")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Check CAMERA_INDEX in config.py")

    seen_today = set()      # person ids already handled in this session
    toast = ("", 0.0)       # (message, time shown)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for face in engine.detect(frame):
            x, y, w, h = face[:4].astype(int)
            person_id, name, score = engine.match(engine.embed(frame, face), gallery)

            color = GREEN if person_id is not None else RED
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name} ({score:.2f})", (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if person_id is not None and person_id not in seen_today:
                seen_today.add(person_id)
                if mark_attendance(person_id):
                    toast = (f"Attendance marked: {name}", time.time())
                    print(toast[0])
                else:
                    toast = (f"{name} already marked today", time.time())

        if toast[0] and time.time() - toast[1] < 3:
            cv2.putText(frame, toast[0], (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)

        cv2.imshow("Attendance (q = quit, r = reload)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            gallery = load_gallery()
            print(f"Reloaded {len(gallery)} registered people.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
