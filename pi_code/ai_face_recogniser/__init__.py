import pickle
import numpy as np
import face_recognition
from pathlib import Path

from .encoder import encode_known_faces

BASE_DIR = Path(__file__).parent
ENCODINGS_PATH = BASE_DIR / "encodings.pkl"
KNOWN_FACES_DIR = BASE_DIR / "known_faces"
FACE_MATCH_TOLERANCE = 0.6

_known_encodings = None


def _load_encodings() -> None:
    global _known_encodings
    if not ENCODINGS_PATH.exists():
        encode_known_faces(KNOWN_FACES_DIR, ENCODINGS_PATH)
    with open(ENCODINGS_PATH, "rb") as f:
        _known_encodings = pickle.load(f)


def is_known_face(image_bgr: np.ndarray) -> bool:
    """Return True if any face in the BGR image matches a known encoding."""
    global _known_encodings
    if _known_encodings is None:
        _load_encodings()

    image_rgb = image_bgr[:, :, ::-1]  # OpenCV BGR -> RGB
    encodings = face_recognition.face_encodings(image_rgb)

    for enc in encodings:
        if any(face_recognition.compare_faces(_known_encodings, enc, tolerance=FACE_MATCH_TOLERANCE)):
            return True
    return False
