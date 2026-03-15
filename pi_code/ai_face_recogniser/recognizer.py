import pickle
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

    def is_known(self, image_bgr: np.ndarray) -> bool:
        """Return True if any face in the BGR image matches a known encoding."""
        if self._encodings is None:
            try:
                self._load()
            except FileNotFoundError as e:
                print(f"[FaceRecogniser] {e}")
                return False

        image_rgb = image_bgr[:, :, ::-1]  # OpenCV BGR -> RGB
        encodings = face_recognition.face_encodings(image_rgb)

        for enc in encodings:
            if any(face_recognition.compare_faces(
                self._encodings, enc, tolerance=self.config.face_match_tolerance
            )):
                return True
        return False
