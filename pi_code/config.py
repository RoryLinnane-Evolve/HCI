import os


class HCIConfig:
    stream_url: str = "http://192.168.1.100:8000/stream"
    face_cooldown: float = 2.0

    def __init__(self):
        self.stream_url = os.getenv("STREAM_URL", "http://192.168.1.100:8000/stream")
        self.face_cooldown = float(os.getenv("FACE_COOLDOWN", "2.0"))