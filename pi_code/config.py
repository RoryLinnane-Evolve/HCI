import os
from pathlib import Path

_BASE_DIR = Path(__file__).parent


class HCIConfig:
    stream_url: str
    face_cooldown: float
    face_dwell_time: float
    known_faces_dir: Path
    encodings_path: Path
    face_match_tolerance: float

    def __init__(self):
        self.stream_url = os.getenv("STREAM_URL", "http://192.168.1.100:8000/stream")
        self.face_cooldown = float(os.getenv("FACE_COOLDOWN", "2.0"))
        self.face_dwell_time = float(os.getenv("FACE_DWELL_TIME", "1.5"))
        self.known_faces_dir = Path(os.getenv("KNOWN_FACES_DIR", _BASE_DIR / "ai_face_recogniser" / "known_faces"))
        self.encodings_path = Path(os.getenv("ENCODINGS_PATH", _BASE_DIR / "ai_face_recogniser" / "encodings.pkl"))
        self.face_match_tolerance = float(os.getenv("FACE_MATCH_TOLERANCE", "0.6"))