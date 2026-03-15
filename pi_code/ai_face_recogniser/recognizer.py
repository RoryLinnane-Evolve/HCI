import pickle
import cv2
import numpy as np
import face_recognition

from config import HCIConfig
from .encoder import encode_known_faces


class FaceRecogniser:
    def __init__(self, config: HCIConfig):
        self.config = config
        self._encodings = None

    def reload(self):
        """Force re-encode from known_faces/ and reload into memory."""
        self._encodings = None
        encode_known_faces(self.config.known_faces_dir, self.config.encodings_path)
        self._load()

    def _load(self):
        if not self.config.encodings_path.exists():
            encode_known_faces(self.config.known_faces_dir, self.config.encodings_path)
        with open(self.config.encodings_path, "rb") as f:
            self._encodings = pickle.load(f)

    def is_known(self, frame_bgr: np.ndarray) -> bool:
        """Return True if any face in the full BGR frame matches a known encoding."""
        if self._encodings is None:
            try:
                self._load()
            except FileNotFoundError as e:
                print(f"[FaceRecogniser] {e}")
                return False

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(frame_rgb)
        encodings = face_recognition.face_encodings(frame_rgb, locations)

        for enc in encodings:
            if any(face_recognition.compare_faces(
                self._encodings, enc, tolerance=self.config.face_match_tolerance
            )):
                return True
        return False
